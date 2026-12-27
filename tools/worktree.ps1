<#
.SYNOPSIS
    Manage isolated Git worktrees for parallel feature development and verified merges into main.
.EXAMPLE
    .\tools\worktree.ps1 new -Branch feat/kan-templates
    .\tools\worktree.ps1 list
    .\tools\worktree.ps1 verify -Branch feat/kan-templates
    .\tools\worktree.ps1 merge -Branch feat/kan-templates
    .\tools\worktree.ps1 remove -Branch feat/kan-templates
#>

param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("new", "list", "verify", "merge", "remove")]
    [string]$Action,

    [Parameter(Mandatory = $false)]
    [string]$Branch = "",

    [Parameter(Mandatory = $false)]
    [string]$BaseBranch = "main",

    [Parameter(Mandatory = $false)]
    [string]$RootDir = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = (git rev-parse --show-toplevel).Trim()
if (-not $RepoRoot) {
    throw "Not inside a Git repository."
}

if (-not $RootDir) {
    $ParentDir = Split-Path -Parent $RepoRoot
    $RepoName = Split-Path -Leaf $RepoRoot
    $RootDir = Join-Path $ParentDir "$RepoName-worktrees"
}

function Get-WorktreePath([string]$BranchName) {
    $Slug = $BranchName -replace "[/\\:\s]+", "-"
    return Join-Path $RootDir $Slug
}

function Invoke-Verify([string]$TargetPath) {
    Push-Location $TargetPath
    try {
        Write-Host "[verify] Running compileall in $TargetPath ..." -ForegroundColor Cyan
        python -m compileall -q main.py web_monitor.py src tests tools
        if ($LASTEXITCODE -ne 0) {
            throw "compileall failed with exit code $LASTEXITCODE"
        }

        Write-Host "[verify] Running unit tests (incl. memory & perf) ..." -ForegroundColor Cyan
        python -m unittest discover -s tests -v
        if ($LASTEXITCODE -ne 0) {
            throw "unit tests failed with exit code $LASTEXITCODE"
        }
        Write-Host "[verify] PASSED." -ForegroundColor Green
    }
    finally {
        Pop-Location
    }
}

switch ($Action) {
    "list" {
        git worktree list
    }

    "new" {
        if (-not $Branch) { throw "Please specify -Branch (e.g. feat/my-feature)." }
        if (-not (Test-Path -LiteralPath $RootDir)) {
            New-Item -ItemType Directory -Path $RootDir | Out-Null
        }
        $WtPath = Get-WorktreePath $Branch
        if (Test-Path -LiteralPath $WtPath) {
            throw "Worktree path already exists: $WtPath"
        }
        git show-ref --verify --quiet "refs/heads/$Branch"
        if ($LASTEXITCODE -eq 0) {
            git worktree add $WtPath $Branch
        }
        else {
            git worktree add -b $Branch $WtPath $BaseBranch
        }
        if ($LASTEXITCODE -ne 0) {
            throw "git worktree add failed."
        }
        Write-Host "[new] Ready: $WtPath (branch: $Branch)" -ForegroundColor Green
        Write-Host "Next: cd '$WtPath' -> develop -> .\tools\worktree.ps1 verify -Branch '$Branch'"
    }

    "verify" {
        $TargetPath = if ($Branch) { Get-WorktreePath $Branch } else { $RepoRoot }
        if (-not (Test-Path -LiteralPath $TargetPath)) {
            throw "Worktree path not found: $TargetPath"
        }
        Invoke-Verify $TargetPath
    }

    "merge" {
        if (-not $Branch) { throw "Please specify -Branch to merge into $BaseBranch." }
        $WtPath = Get-WorktreePath $Branch
        if (-not (Test-Path -LiteralPath $WtPath)) {
            throw "Worktree path not found: $WtPath"
        }

        $WtDirty = (git -C $WtPath status --porcelain)
        if ($WtDirty) {
            throw "Feature worktree has uncommitted changes. Commit or stash them first: $WtPath"
        }

        $MainDirty = (git -C $RepoRoot status --porcelain)
        if ($MainDirty) {
            throw "Main repository has uncommitted changes. Clean it before merging: $RepoRoot"
        }

        # Enforce automated verification gate before merging
        Invoke-Verify $WtPath

        Push-Location $RepoRoot
        try {
            $CurBranch = (git rev-parse --abbrev-ref HEAD).Trim()
            if ($CurBranch -ne $BaseBranch) {
                git checkout $BaseBranch
                if ($LASTEXITCODE -ne 0) { throw "Failed to checkout $BaseBranch" }
            }
            git merge --no-ff $Branch -m "merge: $Branch into $BaseBranch (verified)"
            if ($LASTEXITCODE -ne 0) {
                throw "Merge conflict detected! Resolve in $RepoRoot, re-run verify, then commit."
            }
            Write-Host "[merge] Merged $Branch into $BaseBranch." -ForegroundColor Green
            Write-Host "Reminder: run your manual tests in docs/ACCEPTANCE_CHECKLIST.md before pushing/releasing."
        }
        finally {
            Pop-Location
        }
    }

    "remove" {
        if (-not $Branch) { throw "Please specify -Branch to remove." }
        $WtPath = Get-WorktreePath $Branch
        if (Test-Path -LiteralPath $WtPath) {
            git worktree remove $WtPath
            if ($LASTEXITCODE -ne 0) {
                throw "Failed to remove worktree (check for uncommitted changes): $WtPath"
            }
        }
        git branch -d $Branch
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Branch '$Branch' is not fully merged or could not be deleted automatically (use 'git branch -D' only if intended)."
        }
        Write-Host "[remove] Cleaned up worktree for $Branch." -ForegroundColor Green
    }
}
