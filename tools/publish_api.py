"""把本地提交发布到 GitHub：建公开仓库、上传文件、开 Pages。

github.com 的 git 传输在这台机器上连接不稳定，所以文件改走 api.github.com 的 Git Data 接口上传：
逐个上传文件内容（blob），再用同样的内容建目录树和提交，得到的提交号与本地提交相同。
远端已经有、内容没变的文件不再上传，所以以后每次更新只传改过的文件。

令牌由 Git Credential Manager 提供（git credential fill），只在内存里用，不输出、不落盘。

用法（在 github_web/ 下；平时更新用 git push 就行，push 不上去时再用它）：
    python -B tools/publish_api.py repo      建公开仓库（已存在就跳过）
    python -B tools/publish_api.py push      上传 HEAD 提交并把 main 快进到它（不强行覆盖远端）
    python -B tools/publish_api.py pages     开启 GitHub Pages（main 分支根目录），等构建完成
    python -B tools/publish_api.py info      查看仓库和 Pages 的状态
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

OWNER = "MokingMid"
REPO = "strawberry-ripeness-web"
API = "https://api.github.com"
BRANCH = "main"


def token() -> str:
    p = subprocess.run(["git", "credential", "fill"], input=b"protocol=https\nhost=github.com\n\n", capture_output=True, timeout=120)
    creds = dict(line.split("=", 1) for line in p.stdout.decode("utf-8", "replace").splitlines() if "=" in line)
    t = creds.get("password")
    if not t:
        raise SystemExit("没有可用的 GitHub 登录")
    return t


TOKEN = token()


def call(method: str, path: str, body=None, raw: bytes | None = None, timeout: int = 300, tries: int = 4):
    data = raw if raw is not None else (json.dumps(body).encode("utf-8") if body is not None else None)
    for attempt in range(1, tries + 1):
        req = urllib.request.Request(
            API + path,
            data=data,
            method=method,
            headers={"Authorization": f"Bearer {TOKEN}", "User-Agent": "b2-web-publish", "Accept": "application/vnd.github+json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                txt = r.read()
                return r.status, (json.loads(txt) if txt else None)
        except urllib.error.HTTPError as e:
            txt = e.read()
            try:
                payload = json.loads(txt)
            except Exception:
                payload = txt.decode("utf-8", "replace")
            if e.code in (502, 503, 504) and attempt < tries:
                time.sleep(5 * attempt)
                continue
            return e.code, payload
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            print(f"  连接中断（第 {attempt} 次）：{e.__class__.__name__}", flush=True)
            if attempt < tries:
                time.sleep(5 * attempt)
                continue
            raise


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout


def show(code: int, payload) -> None:
    if code >= 400:
        print(f"  失败 HTTP {code}：{str(payload)[:400]}")
    else:
        print(f"  完成 HTTP {code}")


def do_repo() -> None:
    code, info = call("GET", f"/repos/{OWNER}/{REPO}")
    if code == 200:
        print(f"仓库已存在：{info['html_url']}（{'公开' if not info['private'] else '私有'}）")
        return
    if code != 404:
        show(code, info)
        return
    code, info = call(
        "POST",
        "/user/repos",
        {
            "name": REPO,
            "description": "草莓成熟度照片分析（网页版）：上传照片，在浏览器里数出成熟果实并给出采摘建议",
            "private": False,
            "has_issues": False,
            "has_wiki": False,
            "has_projects": False,
            "auto_init": False,
        },
    )
    if code >= 400:
        show(code, info)
        return
    print(f"已建公开仓库：{info['html_url']}")


def iso(stamp: str) -> str:
    ts, off = stamp.split()
    sign = 1 if off[0] == "+" else -1
    tz = timezone(sign * timedelta(hours=int(off[1:3]), minutes=int(off[3:5])))
    return datetime.fromtimestamp(int(ts), tz).isoformat()


def do_push() -> None:
    commit = git("rev-parse", "HEAD").decode().strip()
    tree = git("rev-parse", "HEAD^{tree}").decode().strip()
    raw = git("cat-file", "commit", "HEAD")
    head, message = raw.split(b"\n\n", 1)
    lines = head.decode("utf-8").splitlines()
    parents = [l[7:] for l in lines if l.startswith("parent ")]
    author = next(l[7:] for l in lines if l.startswith("author "))
    committer = next(l[10:] for l in lines if l.startswith("committer "))

    def person(s: str) -> dict:
        name, rest = s.rsplit(" <", 1)
        email, stamp = rest.split("> ", 1)
        return {"name": name, "email": email, "date": iso(stamp)}

    entries = []
    for rec in git("ls-tree", "-r", "-z", "HEAD").split(b"\0"):
        if rec:
            meta, path = rec.split(b"\t", 1)
            mode, typ, sha = meta.decode().split()
            entries.append((mode, typ, sha, path.decode("utf-8")))
    print(f"本地提交 {commit[:10]}：{len(entries)} 个文件", flush=True)

    # 远端现在指向的提交，以及它已经有的文件内容
    code, ref = call("GET", f"/repos/{OWNER}/{REPO}/git/ref/heads/{BRANCH}")
    remote_head = ref["object"]["sha"] if code == 200 else None
    have = set()
    if remote_head == commit:
        print(f"远端 {BRANCH} 已经是这个提交")
        print("REMOTE_SHA " + remote_head)
        return
    if parents and remote_head not in parents:
        raise SystemExit(f"远端 {BRANCH}（{(remote_head or '无')[:10]}）不是本地提交的父提交：两边有分歧，不强行覆盖，请先处理")
    if remote_head:
        code, rc = call("GET", f"/repos/{OWNER}/{REPO}/git/commits/{remote_head}")
        code, rt = call("GET", f"/repos/{OWNER}/{REPO}/git/trees/{rc['tree']['sha']}?recursive=1")
        have = {e["sha"] for e in rt.get("tree", []) if e.get("type") == "blob"}
        print(f"远端 {BRANCH} 在 {(remote_head or '')[:10]}，已有 {len(have)} 个文件内容", flush=True)

    seeded = False  # 空仓库不能直接写文件（接口报 409）：先放一个很小的文件建出第一个提交，最后再把分支换成我们的提交
    uploaded = 0
    for i, (mode, typ, sha, path) in enumerate(entries, 1):
        if sha in have:
            continue
        blob = git("cat-file", "blob", sha)
        t0 = time.time()
        body = b'{"content":"' + base64.b64encode(blob) + b'","encoding":"base64"}'
        code, out = call("POST", f"/repos/{OWNER}/{REPO}/git/blobs", raw=body, timeout=1800)
        if code == 409 and "empty" in str(out).lower():
            code, out = call(
                "PUT",
                f"/repos/{OWNER}/{REPO}/contents/.gitignore",
                {"message": "init", "content": base64.b64encode(b"# seed").decode("ascii")},
            )
            if code >= 400:
                show(code, out)
                raise SystemExit(1)
            seeded = True
            print("  仓库是空的：先放一个占位文件建出第一个提交", flush=True)
            for _ in range(30):
                c, ref = call("GET", f"/repos/{OWNER}/{REPO}/git/ref/heads/{BRANCH}")
                if c == 200:
                    break
                time.sleep(2)
            code, out = call("POST", f"/repos/{OWNER}/{REPO}/git/blobs", raw=body, timeout=1800)
        ok = code < 400 and isinstance(out, dict) and out.get("sha") == sha
        uploaded += 1
        print(f"  [{i}/{len(entries)}] {path}（{len(blob) / 1e6:.1f} MB，{time.time() - t0:.0f} 秒）：{'指纹一致' if ok else '失败'}", flush=True)
        if not ok:
            show(code, out)
            raise SystemExit(1)
    if not uploaded:
        print("  没有需要上传的文件")

    code, out = call("POST", f"/repos/{OWNER}/{REPO}/git/trees", {"tree": [{"path": p, "mode": m, "type": "blob", "sha": s} for m, _, s, p in entries]}, timeout=300)
    if code >= 400:
        show(code, out)
        raise SystemExit(1)
    print(f"目录树 {out['sha'][:10]}：{'与本地相同' if out['sha'] == tree else '与本地不同！'}", flush=True)

    code, out = call(
        "POST",
        f"/repos/{OWNER}/{REPO}/git/commits",
        {"message": message.decode("utf-8"), "tree": out["sha"], "parents": parents, "author": person(author), "committer": person(committer)},
    )
    if code >= 400:
        show(code, out)
        raise SystemExit(1)
    remote = out["sha"]
    print(f"提交 {remote[:10]}：{'与本地相同' if remote == commit else '与本地不同！'}", flush=True)

    if remote_head is None:
        code, out = call("POST", f"/repos/{OWNER}/{REPO}/git/refs", {"ref": f"refs/heads/{BRANCH}", "sha": remote})
    elif seeded:
        code, out = call("PATCH", f"/repos/{OWNER}/{REPO}/git/refs/heads/{BRANCH}", {"sha": remote, "force": True})
        print("  把分支从占位提交换成上传的提交")
    else:
        code, out = call("PATCH", f"/repos/{OWNER}/{REPO}/git/refs/heads/{BRANCH}", {"sha": remote, "force": False})
    if code >= 400:
        show(code, out)
        raise SystemExit(1)
    print(f"{BRANCH} → {out['object']['sha'][:10]}")
    print("REMOTE_SHA " + remote)


def do_default() -> None:
    code, info = call("GET", f"/repos/{OWNER}/{REPO}")
    if info.get("default_branch") != BRANCH:
        code, out = call("PATCH", f"/repos/{OWNER}/{REPO}", {"default_branch": BRANCH})
        show(code, out)
    else:
        print(f"默认分支已是 {BRANCH}")


def do_pages() -> None:
    code, info = call("GET", f"/repos/{OWNER}/{REPO}/pages")
    if code == 404:
        code, info = call("POST", f"/repos/{OWNER}/{REPO}/pages", {"build_type": "legacy", "source": {"branch": BRANCH, "path": "/"}})
        if code >= 400:
            show(code, info)
            return
        print("已开启 Pages")
    elif code >= 400:
        show(code, info)
        return
    print(f"网址：{info.get('html_url')}  来源：{(info.get('source') or {}).get('branch')} {(info.get('source') or {}).get('path')}")
    for _ in range(60):
        code, info = call("GET", f"/repos/{OWNER}/{REPO}/pages")
        status = info.get("status") if isinstance(info, dict) else None
        print(f"  构建状态：{status}", flush=True)
        if status in ("built", "errored"):
            break
        time.sleep(10)
    code, build = call("GET", f"/repos/{OWNER}/{REPO}/pages/builds/latest")
    if code == 200:
        print(f"最近一次构建：{build.get('status')}  {build.get('commit', '')[:10]}  {build.get('error', {}) or ''}")


def do_info() -> None:
    code, info = call("GET", f"/repos/{OWNER}/{REPO}")
    print({k: info.get(k) for k in ("full_name", "private", "default_branch", "size", "html_url")})
    code, ref = call("GET", f"/repos/{OWNER}/{REPO}/git/ref/heads/{BRANCH}")
    print("main →", (ref.get("object") or {}).get("sha") if isinstance(ref, dict) else ref)
    code, info = call("GET", f"/repos/{OWNER}/{REPO}/pages")
    print("pages:", code, {k: info.get(k) for k in ("status", "html_url", "source", "build_type")} if isinstance(info, dict) else info)
    code, me = call("GET", "/user")
    print("login:", me.get("login") if isinstance(me, dict) else me)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "info"
    {"repo": do_repo, "push": do_push, "default": do_default, "pages": do_pages, "info": do_info}[cmd]()
