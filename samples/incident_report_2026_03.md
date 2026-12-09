# Incident Report IR-2026-031: Heron X2 Loss of Link at Dogger Bank C

## Summary
On 14 March 2026 at 09:42 UTC, Heron X2 unit serial HX2-0117 lost its command-and-control radio link for 94 seconds while inspecting turbine C-47 at the Dogger Bank C wind farm. The drone executed its lost-link procedure, climbed to 140 m, and returned to the vessel autonomously. No damage or injuries occurred.

## Root cause
The investigation found that a firmware update (radio firmware v4.2.0) changed the frequency-hopping table, which caused interference with the vessel's new AIS transponder installed on 2 March 2026. Link quality dropped below threshold whenever the drone was positioned behind the turbine tower relative to the vessel.

## Corrective actions
1. Radio firmware rolled back to v4.1.3 on all units in the fleet (completed 16 March 2026).
2. Firmware v4.2.1 with a corrected hopping table released on 2 April 2026 after 40 hours of interference testing.
3. Pre-flight checklist updated to include an RF spectrum scan when new vessel equipment is installed.
4. Lost-link timeout reduced from 10 seconds to 6 seconds before the return-to-home procedure triggers.

## Owner
Investigation led by Marta Kowalczyk, Head of Flight Safety. Report approved by Dev Ramaswamy (CTO) on 9 April 2026.
