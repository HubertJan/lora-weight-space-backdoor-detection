default:
    just --list

current-env:
    echo $VIRTUAL_ENV

chat model:
    uv run --active cli chat --model {{model}}

cli  *args='':
    poetry run cli {{ args }}
