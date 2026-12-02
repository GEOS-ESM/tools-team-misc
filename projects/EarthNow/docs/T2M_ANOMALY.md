# 2-Meter Temperature Anomaly Product

**Product ID**: `temperature_2m_anomaly_EarthNow`
**Status**: ✅ Production Ready
**Based on**: IDL script `ploteic_tanom2.pro` (instantaneous, 3-day climatology smoothing)

## Quick Start

```bash
uv run python bin/enow_plot.py --product temperature_2m_anomaly_EarthNow \
    --fdate 20260115_00z --pdate 20260115_12z --region conus --style t2m
```

## What It Does

Generates temperature anomaly maps showing °C deviation from 1991-2020 climatology baseline, with lapse rate correction for elevation differences between model and reference topography.

**Output range**: -21°C to +21°C with 256-color gradient (purple → blue → white → yellow → orange → red → grey → light red)

## Implementation

### Algorithm

```
anomaly = T2M - (climatology - 6.0°C/km × (model_elev - ref_elev) / 1000)
```

Steps:
1. Read T2M from model
2. Read climatology (1991-2020 baseline, 3-day smoothing with hourly interpolation)
3. Read model topography (PHIS from tavg1_2d_asm_Nx, converted to meters)
4. Read MERRA-2 reference topography  (const_2d_asm_Nx)
5. Apply lapse rate correction: 6.0°C/km × elevation difference
6. Calculate anomaly and clip to [-21, +21]°C
7. Render with colormap

### Colormap

### Two-Part Topography System

**Why two?** Model topography may differ from standard reference; lapse correction captures elevation difference for accuracy.

**Model Topography (Primary)**
- Source: PHIS from `tavg1_2d_asm_Nx` collection
- Represents actual elevation in model grid
- Registered in conus2kmrp data reader ONLY (does not exist in conus2kmrp)
- Conversion: PHIS (m²/s²) ÷ 9.80665 = elevation (meters)

**Reference Topography (Baseline)**
- Source: MERRA-2 reanalysis (PHIS from `const_2d_asm_Nx` collection)
- Provides consistent climatological baseline
- Automatically regridded to match data grid


## Files

| File | Purpose |
|------|---------|
| `src/earthnow/products/EarthNow/temperature_2m_anomaly.py` | Product entry point, colormap definition |
| `src/earthnow/wxmaps_climatology_utils.py` | Climatology, topography, and anomaly utilities |
| `src/earthnow/data_readers/conus2kmrp.py` | Data reader with PHIS registered |
| `src/earthnow/data_readers/conus2kmfc.py` | Data reader with PHIS registered |
| `src/earthnow/paths.py` | Data path configuration |

## Data Requirements

Paths defined in `src/earthnow/paths.py`, overridable via environment variables:

**Climatology** (1991-2020 baseline):
```
EARTHNOW_CLIMATOLOGY_FILE=/discover/nobackup/npthomas/MERRA2/dailyavgs/daily_climatology/
                          temperature_climatology_19912020.nc
```

**Model Topography** (PHIS from const_2d_asm_Nx):
```
- Automatically read on-the-fly via custom date and reader `conus2kmrp`
```

**Reference Topography** (MERRA-2):
- Automatically read on-the-fly via registered data reader `merra2_constant`

## Customization

**Lapse rate**: Edit `LAPSE_RATE` in `wxmaps_climatology_utils.py` (default: 6.0°C/km)

**Colors/levels**: Edit `ANOMALY_LEVELS` and `ANOMALY_COLORS` in `temperature_2m_anomaly.py`
- Currently: 23 levels (every 2°C from -21 to +21)
- Colors extracted from tanom4.rgb.txt byte indices: [0, 12, 24, 36, 48, 60, 72, 85, 97, 109, 121, 127, 133, 145, 157, 170, 182, 194, 206, 218, 230, 242, 255]

## Performance

- **Processing time**: ~3-6 seconds
- **vs IDL**: 2-3x faster
- **Input**: 1 file (vs 48 for 24-hour average version)

Breakdown:
- Read T2M: 0.5-1 sec
- Read climatology: 0.5-1 sec
- Read model topography: <0.1 sec (file cached)
- Read MERRA-2 reference: 1-2 sec
- Calculate anomaly: <0.1 sec
- Render: 0.5-1 sec

## Functions in `wxmaps_climatology_utils.py`

- `read_climatology_3day_smooth(date, nlons, nlats)` - Read climatology with 3-day smoothing
- `read_merra2_reference_topography(nlons, nlats)` - Read MERRA-2 topography
- `regrid_data(data, target_lons, target_lats)` - Regrid using scipy.ndimage.zoom
- `calculate_temperature_anomaly(t2m_K, clim_K, model_elev)` - Compute anomaly with lapse correction

## Deployment Checklist

**Production Deployment**:
- Set environment variables if using non-default paths
- Verify data files are accessible
- Monitor initial runs

## Technical Details

### PHIS Conversion

- **Input**: Surface geopotential (m²/s²)
- **Conversion**: Divide by gravity (9.80665) to get meters
- **Output**: Elevation in meters


## References

- **IDL Reference**: `links/IDL_BASE/ploteic_tanom2.pro`
- **Colormap File**: `/home/wputman/geos-viz-tools/ColorTables/tanom4.rgb.txt`
- **Climatology**: MERRA-2 1991-2020 daily climatology with 3-day running mean
- **Topography**: Model PHIS (const_2d_asm_Nx) + MERRA-2 reference (2015-01-01)
