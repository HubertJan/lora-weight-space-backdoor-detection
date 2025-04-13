default:
    just --list

cli  *args='':
    poetry run cli {{ args }}
