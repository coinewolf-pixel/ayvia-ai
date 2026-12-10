"""
Ayvia GitHub Publisher — чтение, редактирование и публикация кода напрямую в GitHub (включая приватные репо).
"""
from __future__ import annotations
import _env  # noqa
import os
from github import Github, GithubException


def _get_client(token: str | None = None) -> Github:
    tok = (token or os.getenv("GITHUB_TOKEN", "")).strip()
    if not tok:
        raise ValueError("Не задан GITHUB_TOKEN в .env или в параметрах запроса")
    return Github(tok)


def list_repos(token: str | None = None) -> list[dict]:
    g = _get_client(token)
    out = []
    for r in g.get_user().get_repos(sort="updated")[:30]:
        out.append({
            "full_name": r.full_name,
            "private": r.private,
            "default_branch": r.default_branch,
            "url": r.html_url,
        })
    return out


def read_repo_file(repo_name: str, file_path: str, branch: str | None = None, token: str | None = None) -> dict:
    g = _get_client(token)
    repo = g.get_repo(repo_name)
    ref = branch or repo.default_branch
    contents = repo.get_contents(file_path, ref=ref)
    if isinstance(contents, list):
        return {"type": "dir", "files": [c.path for c in contents]}
    return {
        "type": "file",
        "path": contents.path,
        "sha": contents.sha,
        "content": contents.decoded_content.decode("utf-8", errors="replace"),
    }


def publish_files(
    repo_name: str,
    files: dict[str, str],
    commit_message: str = "Update via Ayvia AI",
    branch: str | None = None,
    token: str | None = None,
) -> dict:
    """
    Создаёт или обновляет набор файлов {путь: содержимое} в репозитории GitHub.
    """
    g = _get_client(token)
    repo = g.get_repo(repo_name)
    target_branch = branch or repo.default_branch
    updated = []

    for path, content in files.items():
        clean_path = path.lstrip("/")
        try:
            existing = repo.get_contents(clean_path, ref=target_branch)
            repo.update_file(
                path=clean_path,
                message=commit_message,
                content=content,
                sha=existing.sha,
                branch=target_branch,
            )
            updated.append({"path": clean_path, "action": "updated"})
        except GithubException as e:
            if e.status == 404:
                repo.create_file(
                    path=clean_path,
                    message=commit_message,
                    content=content,
                    branch=target_branch,
                )
                updated.append({"path": clean_path, "action": "created"})
            else:
                raise

    return {
        "ok": True,
        "repo": repo.full_name,
        "branch": target_branch,
        "commit_message": commit_message,
        "results": updated,
        "url": f"{repo.html_url}/tree/{target_branch}",
    }
