

I am summarizing the archetypes (building classification systems) into this table. This will help me identify what are the inputs of each model and archetypes. Some of these systems could be implemented as part of the backend of the participatory platform application.


<table>
<tr>
<th nowrap>Archetype system</th>
<th nowrap>Archetypes</th>
<th>Model</th>
<th>Trained on</th>
<th>Features required as inputs</th>
<th>Data sources</th>
</tr>

<tr>
<td>Energy-based archetypes (Ang, Y. Q et al.)</td>
<td style="min-width:300px">
<ol>
	<li>Winter evening peaks + pre-1940 buildings</li>
	<li>All-day winter use + electric heating + lower income</li>
	<li>summer peaks + post-war buildings</li>
	<li>daily evening peaks + gas or oil heating + more single-family homes.</li>
</ol>
</td>
<td style="min-width:250px">Random Forest (better than XGBoost)</td>
<td style="min-width:250px">Boston, MA (N = 844)</td>
<td style="min-width:300px">
<ol>
<li>Building age</li>
<li>Building type (single_family vs. two_to_four_dwellings vs. five_or_more_dwellings)</li>
<li>Floor area per dwelling (in square feet)</li>
<li>Stories (count)</li>
<li>Bedrooms per dwelling (count)</li>
<li>Central air conditioning (boolean)</li>
<li>Forced air heating (boolean)</li>
<li>Electric heating (boolean)</li>
<li>Household income (Median of block group)</li>
<li>Renter (boolean)</li>
</ol>
</td>
<td style="min-width:300px">
<ol>
<li>Boston Property Assessment FY2026 (features 1 to 8 and 10): <a href="https://data.boston.gov/dataset/e02c44d2-3c64-459c-8fe2-e1ce5f38a035/resource/ee73430d-96c0-423e-ad21-c4cfb54c8961/download/fy2026-property-assessment-data_rev.csv">fy2026-property-assessment-data_rev.csv</a></li>
<li>Boston Parcels 2025 (links each building to its parcel): <a href="https://data.boston.gov/dataset/d0fe512c-80bd-4ed7-8582-c6ec38aedfa0/resource/604803df-39f0-4c4d-aced-90ec456008c4/download/parcels_2025.zip">parcels_2025.zip</a></li>
<li>ACS 2022 5-year, table B19013, median household income (feature 9): <a href="https://www2.census.gov/programs-surveys/acs/summary_file/2022/table-based-SF/data/5YRData/acsdt5y2022-b19013.dat">acsdt5y2022-b19013.dat</a></li>
<li>Census TIGER 2022 block groups of Massachusetts (links each building to its block group): <a href="https://www2.census.gov/geo/tiger/TIGER2022/BG/tl_2022_25_bg.zip">tl_2022_25_bg.zip</a></li>
</ol>
</td>
</tr>

<tr>
<td>
Middle-housing archetypes (<i>Miranda et al.</i>)
</td>
<td>
<ol>
<li>Courtyard</li>
<li>Stacked duplex</li>
<li>Multiplex</li>
<li>Side-by-side duplex</li>
<li>Stacked fourplex</li>
<li>Stacked triplex</li>
<li>Townhouse</li>
<li>Other</li>
</ol>
</td>
<td>YOLOm11</td>
<td>Chicago (N = 4,824)</td>
<td>
<ol>
    <li>Image of the building (front face)</li>
</ol>
</td>
<td>
<ol>
    <li>Google Street View (GSV)</li>
</ol>
</td>
</tr>
<tr>
<td>Imageable (ours)</td>
<td>
<ol>
<li>mid-rise + vegetation-dominated facade</li>
<li>tall+large footprint</li>
<li>tall + very large footprint + located in a sparse area</li>
</ol>
</td>
<td>
K-means
</td>
<td>
Boston, MA (N = 7,948)
</td>
<td>
<ol>
<li>Unprojected footprint area</li>
<li>Projected footprint area</li>
<li>Longitude difference (east-west extent of the footprint)</li>
<li>Latitude difference (north-south extent of the footprint)</li>
<li>Number of vertices of the footprint (count)</li>
<li>Shape length (perimeter of the footprint)</li>
<li>Complexity</li>
<li>Inverse average segment length</li>
<li>Vertices per area</li>
<li>Average complexity per segment</li>
<li>Isoperimetric quotient (how close the footprint is to a circle)</li>
<li>Mean distance to neighbors (in meters)</li>
<li>Nearest neighbor distance</li>
<li>Concrete (% of the facade photo)</li>
<li>Metal (% of the facade photo)</li>
<li>Glass (% of the facade photo)</li>
<li>Plastic (% of the facade photo)</li>
<li>Asphalt (% of the facade photo)</li>
<li>Brick (% of the facade photo)</li>
<li>Person (% of the facade photo)</li>
<li>Wood (% of the facade photo)</li>
<li>Plaster (% of the facade photo)</li>
<li>Vegetation (% of the facade photo)</li>
</ol>
</td>
<td>
<ol>
<li>Open Buildings 2.5 (to obtain the footprints)</li>
<li>Google Street View (GSV)</li>
</ol>
</td>
</tr>
<tr>
<td>Boston house styles (Ugwoke, B. et al.)</td>
<td>
<ol>
<li>Conventional</li>
<li>Colonial</li>
<li>Two Fam Stack</li>
<li>Decker</li>
<li>Row middle</li>
<li>Semi-Det</li>
<li>Duplex</li>
<li>Row End</li>
<li>Cape</li>
<li>Ranch</li>
<li>Bungalow</li>
</ol>
</td>
<td>Extra trees (Basically random forest but with random splits on feature values)</td>
<td>Boston (N = 3,773)</td>
<td>
<ol>
<li>Height (in meters)</li>
<li>Footprint area (in square meters)</li>
<li>Mean distance to neighbors (in meters)</li>
<li>Concrete (% of the facade photo)</li>
<li>Metal (% of the facade photo)</li>
<li>Glass (% of the facade photo)</li>
<li>Plastic (% of the facade photo)</li>
<li>Asphalt (% of the facade photo)</li>
<li>Brick (% of the facade photo)</li>
<li>Person (% of the facade photo)</li>
<li>Wood (% of the facade photo)</li>
<li>Plaster (% of the facade photo)</li>
<li>Vegetation (% of the facade photo)</li>
<li>Household income (median of block group, in dollars)</li>
<li>Age of residents (median of block group, in years)</li>
<li>White residents, non-Hispanic (% of block group)</li>
<li>Black residents, non-Hispanic (% of block group)</li>
<li>Asian residents, non-Hispanic (% of block group)</li>
<li>Hispanic or Latino residents (% of block group)</li>
<li>Residents aged 25 or more with a bachelor's degree or more (% of block group)</li>
</ol>
</td>
<td>
<ol>
<li>Imageable, with the same footprints and Google Street View photos as the Imageable row (features 1 to 13)</li>
<li>ACS 2022 5-year, by block group, through the <a href="https://api.census.gov/data/2022/acs/acs5">Census API</a> (features 14 to 20): <a href="https://data.census.gov/table/ACSDT5Y2022.B19013">B19013</a> income, <a href="https://data.census.gov/table/ACSDT5Y2022.B01002">B01002</a> age, <a href="https://data.census.gov/table/ACSDT5Y2022.B03002">B03002</a> race and ethnicity, <a href="https://data.census.gov/table/ACSDT5Y2022.B15003">B15003</a> education</li>
<li>Census TIGER 2022 block groups of Massachusetts (map of the block groups, used to find the block group of each building): <a href="https://www2.census.gov/geo/tiger/TIGER2022/BG/tl_2022_25_bg.zip">tl_2022_25_bg.zip</a></li>
<li>Boston Property Assessment FY2026, attribute BLDG_TYPE (the style of each house, used only as the training labels): <a href="https://data.boston.gov/dataset/e02c44d2-3c64-459c-8fe2-e1ce5f38a035/resource/ee73430d-96c0-423e-ad21-c4cfb54c8961/download/fy2026-property-assessment-data_rev.csv">fy2026-property-assessment-data_rev.csv</a></li>
<li>Boston Parcels 2025 (map of the parcels, used to find the property record of each house for the labels): <a href="https://data.boston.gov/dataset/d0fe512c-80bd-4ed7-8582-c6ec38aedfa0/resource/604803df-39f0-4c4d-aced-90ec456008c4/download/parcels_2025.zip">parcels_2025.zip</a></li>
</ol>
</td>
</tr>
</table>

