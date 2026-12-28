# Bash / Zsh: source this file in the current shell after setting TEAM_ROOT.
work() {
    local member=${1-} base project author email
    case "$member" in
        ''|*[!a-zA-Z0-9_-]*) printf '%s\n' '用法：work <成员代号>' >&2; return 2 ;;
    esac
    if [ "$#" -ne 1 ] || [ -z "${TEAM_ROOT-}" ] || [ "${TEAM_ROOT#/}" = "${TEAM_ROOT-}" ]; then
        printf '%s\n' '请设置 TEAM_ROOT 绝对路径，并指定一个成员代号' >&2
        return 2
    fi
    base="${TEAM_ROOT%/}/members/$member"
    project="$base/project"
    if [ ! -d "$project/.git" ] || ! git -C "$project" status -sb; then
        printf '%s\n' '无法进入个人仓库，请检查克隆、目录权限和 Git 所有权。' >&2
        return 1
    fi
    author=$(git -C "$project" config --local --get user.name) || author=''
    email=$(git -C "$project" config --local --get user.email) || email=''
    if [ -z "$author" ] || [ -z "$email" ]; then
        printf '%s\n' '请先为个人仓库配置 user.name 和 user.email。' >&2
        return 1
    fi
    mkdir -p "$base/cache" "$base/tmp" || return 1
    cd "$project" || return 1
    export WORK_USER="$member" WORK_HOME="$base"
    export XDG_CACHE_HOME="$base/cache" TMPDIR="$base/tmp"
    # Let each clone supply its own identity, even after leaving this directory.
    unset GIT_AUTHOR_NAME GIT_COMMITTER_NAME GIT_AUTHOR_EMAIL GIT_COMMITTER_EMAIL
    printf '成员：%s  提交人：%s  目录：%s\n' "$member" "$author" "$PWD"
}
