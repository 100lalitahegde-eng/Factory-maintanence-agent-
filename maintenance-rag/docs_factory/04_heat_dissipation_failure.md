# Maintenance Guide: Heat Dissipation Failure (HDF) (Synthetic)
**Document ID:** SYN-FAC-004 | **Failure Code:** HDF

## Symptoms
- Temperature differential between ambient air and process temperature drops below 8.6 K while rotational speed is below 1,380 RPM.
- Gradual rise in housing temperature without an immediate coolant flow alarm.

## Diagnostic Checks
1. Measure ambient cabinet temperature versus internal process sensor readings.
2. Check cabinet heat-exchanger fans for stalled blades or clogged dust mats.
3. Verify spindle RPM is not lingering in a low-speed, high-load band for extended cycles.

## Fix Steps
1. Increase spindle rotational speed above 1,400 RPM if cutting parameters permit to improve internal airflow.
2. Clean or replace the electrical cabinet and spindle housing fan filter pads.
3. Log the thermal drift event in the shift handoff report and monitor for 30 minutes.
