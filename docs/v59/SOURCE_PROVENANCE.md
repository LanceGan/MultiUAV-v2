# V5.9 Experiment Source

- Source package: `MultiUAV_Data_Config_V5_9.zip`
- Package SHA-256: `c5a64214e04c204ce03e81e8bdb746e48912dd5a3658df0e39002b1347a393d7`
- Imported: 2026-12-04 Asia/Shanghai
- Authoritative scope: V5.9 is a fresh experiment definition. Previous
  V4.3/STC-ALNS experiment decisions are not inputs to this experiment.

The original package files are preserved verbatim:

- `configs/v59/MultiUAV_System_Config_V5_9.json`
- `configs/v59/MultiUAV_Algorithm_Config_V5_9.json`
- `configs/v59/MultiUAV_Task_Scenarios_V5_1.json`
- `configs/v59/MultiUAV_Task_Scenarios_V5.csv`
- `configs/v59/radio_map_manifest_template_V5_9.json`
- `docs/v59/MultiUAV_System_Model_V5_9.md`
- `docs/v59/MultiUAV_Research_Handover_V5_9.md`
- `docs/v59/MultiUAV_Data_Config_README_V5_9.md`

`configs/v59/radio_map_manifest.json` is the project-side actual map interface
that replaces the package's empty template. It binds V5.9 to the user-frozen
G2A/A2G map products without rebuilding or changing their physics.
