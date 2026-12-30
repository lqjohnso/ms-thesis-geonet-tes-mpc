# ms-thesis-geonet-tes-mpc
This repository contains code which simulates sub-optimal and optimal supervisory predictive controllers designed for 
the DC Nanogrid + ReNEWW House networked geothermal with TES system. This is one of the main contributions of Liam Q. 
Johnson's master's thesis, "Predictive Control of a Residential Geothermal Network with Thermal Energy Storage."

--------------------------------------------------------

INSTALLATION
------------

The latest version of ms-thesis-geonet-tes-mpc can be downloaded in .zip format through the code or releases dialog on 
the repo [homepage](https://github.com/lqjohnso/ms-thesis-geonet-tes-mpc).

SETUP
------------

ms-thesis-geonet-tes-mpc requires Python 3.14.6 or greater and the dependencies listed in \_\_main\_\_.py. A .env file must be 
created in the project directory according to .env.example (the name of the file must be the extension, .env, with no prefix) for the simulation to 
be run. This .env requires an Open EI API key for utility rate data, this is free and available at 
https://apps.openei.org/services/api/signup/. An Oikolab API key may be provided if the user wishes to dynamically pull 
weather data for different locations and timeranges without utilizing the Oikolab 
[Weather Data Downloader](https://downloader.oikolab.com/app) externally. Weather data from sources other than Oikolab may be used, 
but please note that the format must be the same as the existing files in data\weather_data (.csv extension, same column header 
naming scheme, UTC datetime indexes). Also note that this simulation platform utilizes local time indexed real historical thermal 
load data for the DC and ReNEWW Houses, which is located in the data\dchouse_data and data\reneww_data directories respectively. 
This means that changing the weather data location without updating the accompanying thermal load data may 
increase the perceived thermal load modeling error excessively and underestimate causal MPC performance.

Once the .env file is created and datafiles are in the correct directories, the software can be run from \_\_main\_\_.py from the
console or from your IDE of choice. The overall simulation configuration is determined by the models, output, and scenario configuration
files that are referenced in \_\_main\_\_.py under "Configuration" &rarr; "Set config filenames to use for simulation." 
The usage of these files is disclosed in the following section.

CONFIGURATION
------------

The .toml configuration files which determine simulation parameters are located in the config directory. Definitions and
units for the variables included in each config file can be found in the docstrings of the constructor, 
"def \_\_init\_\_(...)", of the class they are utilized in. These classes are found in the module whose name matches the config file
type as demonstrated below. Generic config file names are used to represent each type of config file, when in reality 
multiple versions of each config may be created for different simulations. For example, scenario_config_48h_heat.toml is a 
version of scenario_config.toml used for a 48-hour design heating condition.

1. models_config.toml &rarr; models.py
2. output_config.toml &rarr; output.py
3. scenario_config.toml &rarr; scenario.py

For instance, information about the variable cop_map_heat under gshp in models_config.toml can be found in the class HeatPump
in models.py. Doing a simple search of the variable name in models.py should also be sufficient, but ensure that the 
docstring is for def \_\_init\_\_(...) and not the class itself. Since the constructor is a function, the definition 
will be under "Parameters:" not "Attributes:." 

Any variable in a config file which is listed as optional may be commented out, but should never be uncommented and left
unassigned. Default values of optional config variables can be found in the code just following each constructor docstring.

The weather and load datafiles used in the simulation are specified in scenario_config.toml. Always ensure that complete 
data is available during the simulation timerange (t_span) specified. Due to the way data is imported and retimed, failure
to do this may lead to unintended/innacurate simulation results instead of runtime errors. 
The energy rate plans used in the simulation must be referenced using their OpenEI United States Utility Rate Database 
rate labels. Rate labels available for a certain address (as listed on Google Maps) 
or coordinate pair can be found using the lookup_rates.py module. This module is rather simple, and has no config. 
Rather, the variables under "Search Criteria" should be edited within the code itself.

Results from each simulation will be stored in a subfolder under the output directory by default. The output can be 
customized using output_config.toml.

IMPLEMENTATION DETAILS
------------

Please see platform_architecture.pdf for a simplified flowchart which provides an overview of how the simulation 
platform is implemented. Further detail can be found in the accompanying master's thesis referenced in the CITATIONS section.

TROUBLESHOOTING
------------

In case of any issues or questions, feel free to reach out to me at
[liamqjohnson@protonmail.com](mailto:liamqjohnson%40protonmail.com?subject=ms-thesis-geonet-tes-mpc%20Troubleshooting).

CITATIONS
------------

This repository accompanies the following master's thesis:

L. Q. Johnson, “Predictive control of a residential geothermal network with thermal
energy storage,” English, M.S. thesis, Purdue University, Oct. 2026, p. 89. doi: 10.
25394/PGS.34515837.v1 [Online]. Available: https://hammer.purdue.edu/articles/thesis/Predictive_Control_of_a_Residential_Geothermal_Network_with_Thermal_Energy_Storage/34515837

DOI Link: https://doi.org/10.25394/PGS.34515837

BibTeX citation:  
@mastersthesis{johnson2026,  
author={Liam Quentin Johnson},  
title={Predictive Control of a Residential Geothermal Network with Thermal Energy Storage},  
journal={Purdue University Graduate School Research Repository},  
school={Purdue University},  
pages={89},  
year={2026},  
month={10},  
language={English},  
keywords={Thermal energy storage; Heat pumps; Air-source heat pumps; Ground-source heat pumps; District heating networks; District cooling networks; Geothermal district heating and cooling; Networked geothermal; Model predictive control; Testbed design; Residential test house},  
url="https://hammer.purdue.edu/articles/thesis/Predictive_Control_of_a_Residential_Geothermal_Network_with_Thermal_Energy_Storage/34515837",  
doi={10.25394/PGS.34515837.v1}  
}

MIT License
------------
Copyright (c) 2026 Liam Johnson

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.