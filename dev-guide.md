# Dev Guide for Paretune

## Project Structure

This project follows the standard Poetry project structure. For more information, see:
- [Poetry Issue #8713](https://github.com/python-poetry/poetry/issues/8713)
- [Python Packaging Tutorial](https://packaging.python.org/en/latest/tutorials/packaging-projects/)

## Source Code Organization

All source code resides in `src/paretune`.

The codebase is organized into three main directory types:

### 1. Main CLI Directory (`/cli`)
- Contains the primary Typer CLI application
- Houses `main.py`, the entry point for running the CLI

### 2. Shared Directory (`/shared`)
- Contains functionality used across multiple CLI commands
- Modules here are globally accessible throughout the project

### 3. Feature-specific CLI Directories (e.g., `/prompting`, `/training`)
- Each directory implements one or multiple CLI commands
- Command implementation is always in `cli.py` or similar `*_cli.py` file
- Contains all functionality required for the specific command
- Cross-imports between feature directories are not allowed
  - Exception: The main CLI module imports command modules to register all commands

## Concepts and Ideas

All domain specific terminology are explained in [Anytype](anytype://object?objectId=bafyreidyplvmyetasl7ht2a7lzzrifsyir3fmmmc5nmjvlxsx7wrfgxcty&spaceId=bafyreieorkzqmzegus55jn5ptho4bp6jtrzc7anfbd54fo3g5wrbp3j3fu.scoxzd7vu6rz&cid=bafybeich3wx6cdjkgjdm4h27ceps4rufb3si2fikawu5sa66huxx3zos5m&key=zYRz3CH9Z868GRPbgcGiNVorTVqiCoqKc5LR55UNg9h)
