# Mercari Lister

Turns a folder of product photos into a local queue of Mercari Japan listings,
then fills the sell form one item at a time in Chrome. You check each form and
press 出品する yourself.

Built on a Windows laptop, run on an Intel iMac (macOS 13 Ventura). See
`CLAUDE.md` for the rules the code follows.

## Setup (either computer)

```
uv sync
cp config.example.yaml config.local.yaml   # then edit folders and caps
uv run lister set-key                      # paste the Gemini API key; stored in the OS keyring
uv run lister doctor                       # every line should pass
```

## Update the iMac

```
cd ~/mercari-lister && ./scripts/update_imac.sh
```

Status: Phase 0 (foundation). Grouping, cleanup, writing, review and posting
come in later phases.
