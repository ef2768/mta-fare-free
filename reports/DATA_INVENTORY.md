# Part 1 dataset inventory

Analysis window: September 2022 through December 2024.

## MTA Bus Speeds: Beginning 2015 (`cudb-vcni`)

- Role: Primary route travel-performance outcome
- Downloaded rows: 34079
- Downloaded coverage: 2022-09 to 2024-12
- Distinct downloaded route IDs: 337
- Fields: month, borough, day_type, trip_type, route_id, period, total_operating_time, total_mileage, average_speed

## MTA Bus Service Delivered: Beginning 2015 (`6qwi-vjde`)

- Role: Effective service quantity B; not a reliability outcome
- Downloaded rows: 17029
- Downloaded coverage: 2022-09 to 2024-12
- Distinct downloaded route IDs: 337
- Fields: month, borough, day_type, trip_type, route_id, period, actual_number_of_buses, scheduled_number_of_buses, service_delivered

## MTA Bus Stop Ridership Estimates: Beginning 2024 (`fvdm-uavx`)

- Role: Incomplete APC boarding index; not total route ridership Q
- Downloaded rows: 26843
- Downloaded coverage: 2024-01 to 2024-12
- Distinct downloaded route IDs: 357
- Fields: month, weekday, day_type, hour, route_id, trip_type, stop_id, direction_id, stop_sequence, estimated_ridership

## MTA Bus Route Segment Speeds: 2023-2024 (`58t6-89vi`)

- Role: Part 2 segment travel-time mechanism outcome
- Downloaded rows: weekday-peak Local/Limited rows for treated routes and Part 1 donors (2024)
- Downloaded coverage: 2024 weekday peak hours for the Part 2 route set
- Distinct downloaded route IDs: Part 2 analysis routes (see `part2_panel_validation.json`)
- Fields: year, month, timestamp, day_of_week, hour_of_day, route_id, direction, borough, route_type, stop_order, timepoint_stop_id, timepoint_stop_name, timepoint_stop_latitude, timepoint_stop_longitude, next_timepoint_stop_id, next_timepoint_stop_name, next_timepoint_stop_latitude, next_timepoint_stop_longitude, road_distance, average_travel_time, average_road_speed, bus_trip_count, timepoint_stop_georeference, next_timepoint_stop_georeference

## MTA Bus Hourly Ridership: 2020-2024 (`kv7t-n8in`)

- Role: Paid entries only; invalid as treated-route Q while fare-free
- Downloaded rows: metadata only
- Downloaded coverage: not downloaded to not downloaded
- Distinct downloaded route IDs: n/a
- Fields: transit_timestamp, bus_route, payment_method, fare_class_category, ridership, transfers

## MTA Bus Schedules 2023 (`x5mx-4rfs`)

- Role: Future all-day scheduled-trip construction from origin rows
- Downloaded rows: metadata only
- Downloaded coverage: not downloaded to not downloaded
- Distinct downloaded route IDs: n/a
- Fields: schedule_date, day_type, borough, operator, service_id, direction, shape_id, trip_type, route_id, stop_sequence, stop_id, stop_name, schedule_time, origin, destination, school, revenue_stop, timepoint, boarding, alighting, distance_from_start, trip_headsign, block_id, depot_code, bundle

## MTA Bus Schedules 2024 (`udt9-hvjq`)

- Role: Future all-day scheduled-trip construction from origin rows
- Downloaded rows: metadata only
- Downloaded coverage: not downloaded to not downloaded
- Distinct downloaded route IDs: n/a
- Fields: schedule_date, day_type, borough, operator, service_id, direction, shape_id, trip_type, route_id, stop_sequence, stop_id, stop_name, schedule_time, origin, destination, school, revenue_stop, timepoint, boarding, alighting, distance_from_start, trip_headsign, block_id, depot_code, bundle

## Interpretation constraints

- APC stop estimates are retained as an incomplete boarding index, not total `Q`.
- Paid-entry data cannot measure treated-route ridership during the free-fare period.
- Service Delivered is used only to measure effective service quantity `B`.
- No reliability outcome is downloaded, constructed, or analyzed.
