//! A git worktree a session works in (`rusta -w`): a checkout of its own of
//! the repository, so that sessions working at once, or a session and the
//! user, do not step on each other's files.
//!
//! - **Where it is**: under Rusta's data directory,
//!   `session-worktrees/<repository>-<key>/<name>`, apart from the sub-agents'
//!   worktrees, which are swept away when left untouched; a session's stays
//!   until it is removed (`rusta worktree remove`).
//! - **What it holds**: the repository's commit it was made from — `HEAD`, or
//!   the one named — checked out detached, so that it takes no branch from the
//!   repository's other checkouts. Uncommitted work in the repository stays
//!   where it is. The `node_modules`, `.venv` and `venv` folders at the
//!   repository's top are linked into it on Linux and macOS.
//! - **Its name**: one given is reused when the worktree exists, which is how a
//!   session resumed with the same name finds it again; without one, a new
//!   worktree is named for the time it was made.

use std::path::{Path, PathBuf};

use crate::worktree::{git_text, link_dependencies};

/// The longest name a session worktree may have.
const MAX_NAME_LEN: usize = 64;

/// A session's worktree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionWorktree {
    /// Its name.
    pub name: String,
    /// Where it is.
    pub path: PathBuf,
    /// Where the session works: the folder the session was started in,
    /// within the repository, in the worktree.
    pub cwd: PathBuf,
    /// The commit it was made from, when it was made now.
    pub made_from: Option<String>,
}

/// A session worktree of a repository, as `rusta worktree list` shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListedWorktree {
    pub name: String,
    pub path: PathBuf,
    /// The commit checked out, abbreviated, and its branch when it is on one.
    pub head: String,
    /// Whether it has uncommitted changes.
    pub changed: bool,
}

/// Where the session worktrees of all repositories are: `home` is Rusta's
/// data directory.
#[must_use]
pub fn worktrees_home(home: &Path) -> PathBuf {
    home.join("session-worktrees")
}

/// The session worktree `name` of the repository `cwd` is in, made from
/// `base` (`HEAD` when `None`) if it does not exist yet, or a new one named
/// for the time when `name` is `None`. `home` is where session worktrees
/// are ([`worktrees_home`]).
///
/// # Errors
/// `cwd` is not in a git repository, the name is not one a folder can have,
/// `base` was given for a worktree that exists, or git fails.
pub async fn open(
    cwd: &Path,
    home: &Path,
    name: Option<&str>,
    base: Option<&str>,
) -> Result<SessionWorktree, String> {
    let (top, within) = repository(cwd).await?;
    let name = match name {
        Some(name) => valid_name(name)?.to_string(),
        None => chrono::Local::now()
            .format("session-%Y%m%d-%H%M%S")
            .to_string(),
    };
    let path = repository_folder(home, &top).join(&name);
    if path.exists() {
        if !is_worktree_of(&path, &top).await {
            return Err(format!(
                "{} exists, but is no worktree of {}",
                path.display(),
                top.display()
            ));
        }
        if base.is_some() {
            return Err(format!(
                "the worktree {name} exists; --worktree-base names the commit only a new one \
                 is made from"
            ));
        }
        return Ok(SessionWorktree {
            cwd: path.join(&within),
            name,
            path,
            made_from: None,
        });
    }
    let base = base.unwrap_or("HEAD");
    let commit = git_text(
        &top,
        &[
            "rev-parse",
            "--verify",
            "--quiet",
            &format!("{base}^{{commit}}"),
        ],
        &[],
    )
    .await
    .map_err(|_| format!("{base} names no commit of {}", top.display()))?;
    let commit = commit.trim().to_string();
    let parent = path.parent().expect("a worktree's folder has a parent");
    crate::private_fs::create_dir_all_async(parent)
        .await
        .map_err(|e| format!("{}: {e}", parent.display()))?;
    let path_text = path.display().to_string();
    git_text(
        &top,
        &[
            "worktree", "add", "--detach", "--quiet", &path_text, &commit,
        ],
        &[],
    )
    .await?;
    link_dependencies(&top, &path).await;
    Ok(SessionWorktree {
        cwd: path.join(&within),
        name,
        path,
        made_from: Some(commit),
    })
}

/// The session worktrees of the repository `cwd` is in, by name.
///
/// # Errors
/// `cwd` is not in a git repository.
pub async fn list(cwd: &Path, home: &Path) -> Result<Vec<ListedWorktree>, String> {
    let (top, _) = repository(cwd).await?;
    let folder = repository_folder(home, &top);
    let Ok(entries) = std::fs::read_dir(&folder) else {
        return Ok(Vec::new());
    };
    let mut listed = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !is_worktree_of(&path, &top).await {
            continue;
        }
        let commit = git_text(&path, &["rev-parse", "--short", "HEAD"], &[])
            .await
            .unwrap_or_default();
        let branch = git_text(&path, &["symbolic-ref", "--quiet", "--short", "HEAD"], &[])
            .await
            .ok()
            .map(|branch| branch.trim().to_string())
            .filter(|branch| !branch.is_empty());
        let head = match branch {
            Some(branch) => format!("{} on {branch}", commit.trim()),
            None => commit.trim().to_string(),
        };
        let changed = git_text(&path, &["status", "--porcelain"], &[])
            .await
            .is_ok_and(|status| !status.trim().is_empty());
        listed.push(ListedWorktree {
            name: entry.file_name().to_string_lossy().into_owned(),
            path,
            head,
            changed,
        });
    }
    listed.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(listed)
}

/// Remove the session worktree `name` of the repository `cwd` is in, with
/// git's record of it, and return where it was. One with uncommitted changes
/// is removed only when `force` is set.
///
/// # Errors
/// There is no such worktree, or git refuses.
pub async fn remove(cwd: &Path, home: &Path, name: &str, force: bool) -> Result<PathBuf, String> {
    let (top, _) = repository(cwd).await?;
    let path = repository_folder(home, &top).join(valid_name(name)?);
    if !is_worktree_of(&path, &top).await {
        return Err(format!(
            "{name} is no session worktree of {}",
            top.display()
        ));
    }
    let path_text = path.display().to_string();
    let mut args = vec!["worktree", "remove"];
    if force {
        args.push("--force");
    }
    args.push(&path_text);
    git_text(&top, &args, &[]).await.map_err(|e| {
        if force {
            e
        } else {
            format!("{e}; --force removes it with its changes")
        }
    })?;
    Ok(path)
}

/// The top of the repository `cwd` is in, and `cwd` within it.
async fn repository(cwd: &Path) -> Result<(PathBuf, PathBuf), String> {
    let top = git_text(cwd, &["rev-parse", "--show-toplevel"], &[])
        .await
        .map_err(|_| format!("{} is not in a git repository", cwd.display()))?;
    let within = git_text(cwd, &["rev-parse", "--show-prefix"], &[]).await?;
    Ok((PathBuf::from(top.trim()), PathBuf::from(within.trim())))
}

/// Where the repository at `top` keeps its session worktrees: its name and a
/// key of its path, so that two repositories of one name do not share it.
fn repository_folder(home: &Path, top: &Path) -> PathBuf {
    let name = top
        .file_name()
        .map_or_else(|| "repository".into(), |name| name.to_string_lossy());
    let key = crate::prompt::prompt_fingerprint(&[&top.to_string_lossy()]);
    worktrees_home(home).join(format!("{name}-{}", &key[..8]))
}

/// `name` when a worktree folder can have it: letters, digits, `.`, `_` and
/// `-`, not starting with `.` or `-`, at most [`MAX_NAME_LEN`] characters.
fn valid_name(name: &str) -> Result<&str, String> {
    let fine = !name.is_empty()
        && name.len() <= MAX_NAME_LEN
        && !name.starts_with(['.', '-'])
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    if fine {
        Ok(name)
    } else {
        Err(format!(
            "{name:?} is no worktree name: use letters, digits, `.`, `_` and `-`, up to \
             {MAX_NAME_LEN} characters, not starting with `.` or `-`"
        ))
    }
}

/// Whether `path` is a worktree of the repository at `top`.
async fn is_worktree_of(path: &Path, top: &Path) -> bool {
    if !path.join(".git").is_file() {
        return false;
    }
    let common = |dir: &Path| {
        let dir = dir.to_path_buf();
        async move {
            git_text(
                &dir,
                &["rev-parse", "--path-format=absolute", "--git-common-dir"],
                &[],
            )
            .await
            .ok()
            .map(|text| PathBuf::from(text.trim()))
            .and_then(|path| std::fs::canonicalize(path).ok())
        }
    };
    match (common(path).await, common(top).await) {
        (Some(theirs), Some(ours)) => theirs == ours,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn git(dir: &Path, args: &[&str]) {
        let status = std::process::Command::new("git")
            .current_dir(dir)
            .args(["-c", "user.name=T", "-c", "user.email=t@example.com"])
            .args(args)
            .stdout(std::process::Stdio::null())
            .status()
            .unwrap();
        assert!(status.success(), "git {args:?}");
    }

    /// A repository with two commits and an uncommitted change, and a
    /// subfolder.
    fn repository() -> tempfile::TempDir {
        let repo = tempfile::tempdir().unwrap();
        git(repo.path(), &["init", "-q"]);
        std::fs::create_dir(repo.path().join("app")).unwrap();
        std::fs::write(repo.path().join("app/notes.txt"), "first\n").unwrap();
        git(repo.path(), &["add", "-A"]);
        git(repo.path(), &["commit", "-qm", "first"]);
        std::fs::write(repo.path().join("app/notes.txt"), "second\n").unwrap();
        git(repo.path(), &["commit", "-qam", "second"]);
        std::fs::write(repo.path().join("app/notes.txt"), "uncommitted\n").unwrap();
        repo
    }

    #[tokio::test]
    async fn a_worktree_is_made_reused_listed_and_removed() {
        let repo = repository();
        let data = tempfile::tempdir().unwrap();
        let cwd = repo.path().join("app");

        let made = open(&cwd, data.path(), Some("fix-auth"), None)
            .await
            .unwrap();
        assert!(made.made_from.is_some());
        assert_eq!(
            made.cwd,
            made.path.join("app"),
            "the session's folder within"
        );
        assert_eq!(
            std::fs::read_to_string(made.cwd.join("notes.txt")).unwrap(),
            "second\n",
            "HEAD, without the uncommitted change"
        );
        assert_eq!(
            std::fs::read_to_string(cwd.join("notes.txt")).unwrap(),
            "uncommitted\n",
            "the repository's own work stays"
        );

        let again = open(&cwd, data.path(), Some("fix-auth"), None)
            .await
            .unwrap();
        assert_eq!(again.path, made.path);
        assert_eq!(again.made_from, None, "reused");
        let err = open(&cwd, data.path(), Some("fix-auth"), Some("HEAD~1"))
            .await
            .unwrap_err();
        assert!(err.contains("--worktree-base"), "{err}");

        let older = open(&cwd, data.path(), Some("older"), Some("HEAD~1"))
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(older.cwd.join("notes.txt")).unwrap(),
            "first\n"
        );

        std::fs::write(made.cwd.join("notes.txt"), "worked on\n").unwrap();
        let listed = list(&cwd, data.path()).await.unwrap();
        let names: Vec<(&str, bool)> = listed
            .iter()
            .map(|worktree| (worktree.name.as_str(), worktree.changed))
            .collect();
        assert_eq!(names, [("fix-auth", true), ("older", false)]);

        let err = remove(&cwd, data.path(), "fix-auth", false)
            .await
            .unwrap_err();
        assert!(err.contains("--force"), "{err}");
        remove(&cwd, data.path(), "fix-auth", true).await.unwrap();
        remove(&cwd, data.path(), "older", false).await.unwrap();
        assert!(list(&cwd, data.path()).await.unwrap().is_empty());
        assert!(remove(&cwd, data.path(), "older", false).await.is_err());
    }

    #[tokio::test]
    async fn names_and_places_are_checked() {
        let data = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let err = open(outside.path(), data.path(), None, None)
            .await
            .unwrap_err();
        assert!(err.contains("is not in a git repository"), "{err}");

        let repo = repository();
        for bad in ["", "../up", ".hidden", "-flag", "a/b", &"x".repeat(65)] {
            assert!(
                open(repo.path(), data.path(), Some(bad), None)
                    .await
                    .is_err(),
                "{bad}"
            );
        }
        let err = open(repo.path(), data.path(), Some("ok"), Some("no-such-ref"))
            .await
            .unwrap_err();
        assert!(err.contains("names no commit"), "{err}");

        let generated = open(repo.path(), data.path(), None, None).await.unwrap();
        assert!(generated.name.starts_with("session-"), "{}", generated.name);
    }
}
