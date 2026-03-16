# CHANGELOG

This changelog records project development history.  
Entries marked **Public release** were published to GitHub.

## [0.5.0] - 2026-03-16
### Public release
- First public release on GitHub


### Internal changes
- Removed generated example artifacts
- Standardized repository layout

## [0.4.5] - 2026-03-16
- organized examples for github release

## [0.4.4] - 2026-03-14
- updated init top level to export schema_inspect methods
- Updated readme to template format
- Updated license to template standard

## [0.4.3] - 2026-03-10
- converted to use PROVIDER_OPENAI, PROVIDER_VENICE constants consistent with WrapAI

## [0.4.2] - 2026-02-27
- Add emits to helpers

## [0.4.1] - 2026-02-23
- Minor changes to master branch for examples and required fields
- Small change making source_prefix optional and defaulting to project

## [0.4.0] - 2026-02-23
- New starting master

## [0.3.6] - 2026-02-23
- Refactored provider_env to utils
- Created three top level helper modules
  - ingest.py
  - query.py
  - inspect.py
- Updated examples to cover use of helpers
- LAST update in this branch before merging into master

## [0.3.5] - 2026-02-21
- added store_info.py
- updated chroma_store.py for iter_records

## [0.3.4] - 2026-02-18
- added retrieval and context_payload.py
- updated query_db.py
- Now have context for ai to use in prompts

## [0.3.3] - 2026-02-18
- added replace_source_safe

## [0.3.2] - 2026-02-18
- Combined examples into one large example
- adding batching, budgets and defaults to providers eliminating in build_db so it is in library
- add safe_chunking to chunking eliminating in build_db so it is in library

## [0.3.1] - 2026-02-17
- Cleared minor linter warnings

## [0.3.0] - 2026-02-17
- Prep for next stage

## [0.2.0] - 2026-02-17
- Complete restructure best practice


## [0.1.0] - 2026-02-17
- Initial commit before restructure
