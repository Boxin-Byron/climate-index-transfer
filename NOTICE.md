# Rights and attribution

Copyright © 2026 Boxin-Byron. All rights reserved in the original code, documentation, figures and other original portions of this repository. Publication grants no additional license to use, modify, redistribute or sublicense them. Rights under applicable law and the [GitHub Terms of Service](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service) are unaffected. Contact the repository owner for permission before reuse.

Third-party material retains its own terms. This notice does not claim ownership of the underlying observations, third-party software, publications or their results.

| Material | Source and terms |
| --- | --- |
| `third_party/DL_ENSO`, CNN methodology and adaptations in `replication/` | Jeong-Hwan Kim, 2019. [DL_ENSO](https://github.com/jeonghwan723/DL_ENSO/tree/0177b308669dbacf05d332a9933d2b2632f0a3c6), [MIT](third_party/DL_ENSO-MIT.txt). The adapted experiments use PyTorch or TensorFlow compatibility mode, local file resolution, explicit seeds and additional validation. |
| `third_party/DeepENSO` | Tang Li, Alexey Fedorov, Soong-Ki Kim, Senlin Xie, Anfeng Hu and Demetra Yancopoulos, 2026. [DeepENSO model codes and prediction outputs](https://doi.org/10.5281/zenodo.20254647), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Python sources from DeepENSO_model.zip, directory layout retained, line endings and end-of-file whitespace normalized. No model weights or masks included. |
| Original climate fields, archived labels and derived summaries | Jie Hu, Tianqiang Huang, Bin Weng and Lijun You, 2021. [Res-CNN_ENSO, v1.0.0](https://doi.org/10.5281/zenodo.4646653), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Raw NetCDF files excluded. This project derives hindcasts, area averages and evaluation statistics. |
| Reference forecasts and published scores | Ham, Kim and Luo, 2019. [Deep learning for multi-year ENSO forecasts](https://doi.org/10.1038/s41586-019-1559-7). Published numbers are identified separately from our replications. |
| External index comparisons | Data provided by [NOAA Physical Sciences Laboratory](https://psl.noaa.gov/) and [NOAA Climate Prediction Center](https://www.cpc.ncep.noaa.gov/). Monthly products were averaged into overlapping seasons. See [the inventory](docs/data.md). |
| Daily 10 m zonal wind | NCEP/NCAR Reanalysis 1 data provided by NOAA PSL, Boulder, Colorado, USA. [Dataset and citation](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html). Kalnay et al. (1996). The analysis uses regional daily means and preserves the time order within each month. |
| Satellite radiation and the Southern Oscillation Index | NOAA PSL, Boulder, Colorado, USA, provided the [interpolated OLR fields](https://psl.noaa.gov/data/gridded/data.interp_OLR.html), the [central equatorial Pacific OLR index](https://psl.noaa.gov/data/timeseries/month/OLR/) and the [station SOI from the Climatic Research Unit](https://psl.noaa.gov/data/timeseries/month/SOI/). |
| Monthly sea-level pressure | HadSLP2r from the [Met Office Hadley Centre](https://www.metoffice.gov.uk/hadobs/), © British Crown Copyright. [Allan and Ansell (2006)](https://journals.ametsoc.org/view/journals/clim/19/22/jcli3937.1.xml) and [HadSLP2 terms](https://www.metoffice.gov.uk/hadobs/hadslp2/terms_and_conditions.html). |
| Upper-ocean salinity | [EN.4.2.2](https://www.metoffice.gov.uk/hadobs/en4/) analyses, © British Crown Copyright, Met Office, 2021. Provided under the [Non-Commercial Government Licence v2.0](https://www.nationalarchives.gov.uk/doc/non-commercial-government-licence/version/2/). [Met Office terms](https://www.metoffice.gov.uk/hadobs/en4/terms_and_conditions.html). |

The salinity inputs use monthly final analyses from the g10 distribution. See [Good, Martin and Rayner (2013)](https://doi.org/10.1002/2013JC009067) for EN4 and [Gouretski and Reseghetti (2010)](https://doi.org/10.1016/j.dsr.2010.03.011) for the g10 bathythermograph corrections. We acknowledge the World Ocean Database, Argo, GTSPP and the Arctic Synoptic Basin-wide Oceanography project as [EN4 contributors](https://www.metoffice.gov.uk/hadobs/en4/en4-2-2-data-sources.html). Only the salinity fields and their analysis weights were extracted for this study. The weights were used for quality checks.

The [input manifest](docs/physical.sha256) identifies the wind and salinity files by filename and checksum. No source fields or derived time series from these products are distributed here.

No endorsement by the authors or source institutions is implied.
