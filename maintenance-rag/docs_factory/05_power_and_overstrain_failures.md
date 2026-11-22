# Maintenance Guide: Power Failure (PWF) & Overstrain Failure (OSF) (Synthetic)
**Document ID:** SYN-FAC-005 | **Failure Codes:** PWF, OSF

## Symptoms
- **PWF Triggered:** Calculated mechanical power (Torque × Rotational Speed) falls below 3,500 W or exceeds 9,000 W.
- **OSF Triggered:** Product of tool wear (min) and torque (Nm) exceeds product-type thresholds (L: 11,000 | M: 12,000 | H: 13,000 min·Nm).

## Diagnostic Checks
1. Review the active part program to confirm whether the batch is Product Type L (Low), M (Medium), or H (High).
2. Check live torque meter readings against current tool wear minutes in the controller.
3. Inspect the main drive inverter for voltage sags or phase imbalance.

## Fix Steps
1. For **OSF**, immediately perform a standard tool change to reset tool wear minutes to zero.
2. For **PWF**, adjust spindle speed and depth-of-cut so operational power stays between 4,500 W and 8,000 W.
3. Recalibrate the torque sensor if idle torque reads above 1.5 Nm.
