# Large processed files

`part2_reduced_form_panel.csv` is excluded from git because it exceeds GitHub's 100 MB file limit (~109 MB).

Regenerate after cloning:

```powershell
python -m analysis.build_part2_panel
python -m analysis.estimate_part2
```

Other Part 2/3 outputs remain in this folder.
