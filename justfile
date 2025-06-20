default:
    just --list

current-env:
    echo $VIRTUAL_ENV

cli  *args='':
    poetry run cli {{ args }}
