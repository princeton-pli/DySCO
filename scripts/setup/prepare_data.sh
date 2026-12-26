#!/bin/sh
# Run from the repository root. Archives contain paths relative to data_eval/.
set -eu
group=${1:-longproc}
data_dir=data_eval
base_url=https://huggingface.co/datasets/PrincetonPLI/DySCO/resolve/main

case "$group" in
    longproc|128k|all) ;;
    *) echo "Usage: $0 [longproc|128k|all]" >&2; exit 2 ;;
esac
mkdir -p "$data_dir"
stage=$(mktemp -d "$data_dir/.prepare.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
trap 'exit 1' HUP INT TERM

extract_archive() {
    archive=$1
    shift
    wget -q --show-progress "$base_url/$archive" -O "$stage/$archive"
    unzip -qo "$stage/$archive" "$@" -d "$stage"
}

files_ready() {
    directory=$1
    shift
    for file do
        [ -s "$directory/$file" ] || return 1
    done
}

prepare_longproc() {
    set -- longproc/path_walking/path_walking_16k.json longproc/path_walking/prompts.yaml
    if files_ready "$data_dir" "$@"; then
        echo "Path Walking is ready in $data_dir/longproc"
        return
    fi
    extract_archive data_eval_longproc.zip
    files_ready "$stage" "$@"
    cp -R "$stage/longproc" "$data_dir/"
}

prepare_128k() {
    set -- mrcr/2needle_128k.json mrcr/4needle_128k.json mrcr/8needle_128k.json lbv2/data_128k.json
    if files_ready "$data_dir" "$@"; then
        echo "The 128K datasets are ready in $data_dir"
        return
    fi
    extract_archive data_eval_128k.zip "$@"
    files_ready "$stage" "$@"
    mkdir -p "$data_dir/mrcr" "$data_dir/lbv2"
    for file do
        mv -f "$stage/$file" "$data_dir/$file"
    done
}

case "$group" in
    longproc) prepare_longproc ;;
    128k) prepare_128k ;;
    all) prepare_longproc; prepare_128k ;;
esac
