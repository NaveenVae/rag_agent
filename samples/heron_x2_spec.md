# Heron X2 Inspection Drone — Technical Specification

## Overview
The Heron X2 is Northwind Robotics' second-generation autonomous inspection drone, released in September 2025. It replaces the Heron X1 and is designed for blade and tower inspections on offshore wind turbines up to 260 m tip height.

## Airframe and performance
- Configuration: coaxial hexacopter
- Maximum take-off weight: 9.4 kg
- Flight time: 52 minutes with standard payload (X1: 38 minutes)
- Maximum wind resistance: 18 m/s sustained, 23 m/s gusts
- Operating temperature: -20 °C to +45 °C
- Ingress protection: IP55
- Maximum range from vessel: 8 km

## Sensors
- Primary camera: 61 MP full-frame RGB with 24–105 mm optical zoom
- Thermal camera: 640×512 radiometric LWIR
- LiDAR: 905 nm, 240 m range, used for blade-distance keeping at 8 m
- Positioning: dual-band RTK GNSS with ±2 cm accuracy

## Autonomy
The Heron X2 runs the BladeSense 3.1 autonomy stack. A full three-blade inspection takes an average of 21 minutes, compared to 34 minutes for the X1. BladeSense detects leading-edge erosion, lightning damage, and cracks down to 0.3 mm width, flagging findings with a severity score from 1 (cosmetic) to 5 (stop turbine).

## Battery
Hot-swappable 22,000 mAh LiPo packs. A pack is rated for 400 charge cycles before capacity drops below 80%. Charging from 10% to 90% takes 48 minutes on the vessel charging station.

## Pricing and availability
List price is EUR 68,000 per unit, including one year of BladeSense software updates. Additional software years cost EUR 9,500 per unit per year. Lead time is 10 weeks.
