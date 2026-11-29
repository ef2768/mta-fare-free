# Part 2 panel notes

This panel joins 2024 weekday-peak APC stop/hour boarding estimates to
Local/Limited timepoint-segment travel times for treated routes and
Part 1 selected donors. Stops are assigned to segments using APC
`stop_sequence` between each segment's origin and destination timepoints.

- Rows: 365507
- Routes: 99
- Primary weekday-peak rows: 365507
- Free-fare rows: 14991
- APC boarding share mapped to segments: 0.9375095540927798
- Sample definition: weekday peak hours 07:00–09:59 and 16:00–18:59 only.
- Segment service labels preserve Local, Limited, and pooled cells, but
  APC boardings were aggregated across Local/Limited trip_type; therefore
  the boarding exposure does not support service-type-specific estimates.

Limitations:

- APC begins in January 2024, so there is no pre-pilot APC window.
- Identification uses free months on pilot routes versus paid months
  after resumption, plus paid donor routes throughout 2024.
- Segment travel time includes running time and all stop delays, not
  door-open dwell alone.
- Alighting time per passenger is assumed unchanged by fare policy.
