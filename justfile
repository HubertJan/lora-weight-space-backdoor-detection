default:
    just --list

cli  *args='':
    poetry run cli {{ args }}

pip-install-macos-arm-torch:
    bash install-macos-arm

pip-install-cpu:
    bash install-cpu.sh