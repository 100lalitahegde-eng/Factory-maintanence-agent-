# Maintenance Guide: Sensor Calibration & Fault Diagnosis (Synthetic)
**Document ID:** SYN-FAC-007 | **Subsystems:** Torque & Temperature Sensors

## Temperature Sensor Fault vs. Real Overheat
1. Compare the primary spindle PT100 sensor against the secondary chiller return sensor.
2. If the reading jumps instantaneously by >15°C in 1 second or displays `-99°C` / `999°C`, diagnose a broken wire or failed PT100 probe rather than a real thermal overheat.
3. Use a calibrated handheld infrared thermometer on the front bearing housing to confirm actual physical temperature.

## Torque Sensor Calibration
1. Recalibrate every 500 operating hours or after any spindle crash event.
2. Warm up the spindle at 3,000 RPM for 10 minutes with no tool mounted.
3. Run diagnostic routine `CAL-TRQ-01` in maintenance mode to zero the strain-gauge offset.
