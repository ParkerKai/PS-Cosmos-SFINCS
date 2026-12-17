%% Make large-scale CoSMoS-PS domains
% v01   Nederhoff   2023-03-02  create boundaries
% v02   Nederhoff   2023-04-06  added ASCII back
% v04   Nederhoff   2024-03-13  included water levels, setup and wflow discharge
% v05   Nederhoff   2024-05-31  redid with latest files and shit
% v07   Nederhoff   2024-09-12  included CDF correction
% v08   Nederhoff   2024-12-09  changed settings slightly
clear all
close all
clc
addpath('p:\CoSMoS_PS\_repos\00_functions\')
warning off

% Settings
destout         = 'p:\CoSMoS_PS\08_larger_domains\04_modelruns\version017\20250516_tideonly_MHHW_v3\';
copyfile('p:\CoSMoS_PS\08_larger_domains\03_modelsetup\version017_50m\', destout)
years_wanted                        = 100;
tspinup                             = 7;
SLRs                                = [0, 0.25, 0.5, 1, 1.5, 2, 3];                   
SLRs                                = [0, 3];                   
CDF_correction                      = 0;            % 0 mean we do not take it into account and 1 is we do
how_CDF                             = 0;            % 0 means we take the mean, a integer means we take specific member
Hs_to_setup                         = 0.20;
tide_only 		                    = 1;
flavor_tide_only                    = 2;            % MHHW

% Locations of data files
years_wanted_db = 1941:2023;                    % trying to run the entire time series
dir_waves       = 'k:\20240911_CDFs_Kai\01_waves\';
dir_discharge   = 'k:\20240911_CDFs_Kai\03_hydrology_';
dir_wl_ERA5     = 'k:\20240911_CDFs_Kai\02_waterlevels_ERA5\';
dir_wl_tide     = 'k:\20240911_CDFs_Kai\\02_waterlevels_tidal\';
dir_wl_diff     = 'k:\20240911_CDFs_Kai\02_waterlevels_diff\';

% Cheating
waterlevel_model_stored = 'k:\20241005_storage_modelsetup_version016\';

% Coordinate system
cs.name         = 'WGS 84 / UTM zone 10N';
cs.type         = 'projected';

% Riverine points
M_river         = m_shaperead('p:\CoSMoS_PS\08_larger_domains\01_data\shapefiles\riverine_inflow_points');
f_dis           = 'p:\CoSMoS_PS\08_larger_domains\01_data\rivers\20230512_read_discharges\';

% model extent
shapefile       = 'p:\CoSMoS_PS\08_larger_domains\01_data\boxes\model_extent';
M               = m_shaperead(shapefile);
count_runs      = 0;

%% Loop over SLR
for ss = 1:length(SLRs)

    % Load main wave setup
    if tide_only ~= 1
        disp(['Working on waves for entire area for SLR', sprintf('%03d', SLRs(ss)*100)])
        dir_waves_now                       = [dir_waves, sprintf('%03d', SLRs(ss)*100)];
        for yy = 1:length(years_wanted_db)
    
            % Define variable name
            fnc                                 = [dir_waves_now, filesep, 'ERA5_', num2str(years_wanted_db(yy)), '_Diff.nc'];
            disp([' ', num2str(years_wanted_db(yy))])
    
            % Setup the basics
            if yy == 1
    
                % Get coordinates
                setup.lon                       = nc_varget(fnc, 'lon');
                setup.lat                       = nc_varget(fnc, 'lat');
                [setup.x, setup.y]              = convertCoordinates(setup.lon, setup.lat,'CS1.name','WGS 84','CS1.type','geo','CS2.name','WGS 84 / UTM zone 10N','CS2.type','xy');
    
                % Get time and hs
                setup.time                      = nc_varget(fnc, 'time');
                setup.Hs                        = nc_varget(fnc, 'Hs');
                setup.cmip_diff                 = nc_varget(fnc, 'cmip_diff');
    
            else
    
                % Get time and hs
                setup.time                      = [setup.time; nc_varget(fnc, 'time')];
                setup.Hs                        = [setup.Hs; nc_varget(fnc, 'Hs')];
                setup.cmip_diff                 = [setup.cmip_diff nc_varget(fnc, 'cmip_diff')];
    
            end
        end

        % Convert time
        setup.time  = double(setup.time)/24 + datenum(1941,1,1);
    
        % Use CMIP6 results and if so how?
        if CDF_correction == 1
    
            % Select member or determine mean
            if how_CDF == 0
                correction_Hs = squeeze(mean(setup.cmip_diff,1));
            else
                correction_Hs = squeeze(setup.cmip_diff(how_CDF, :, :));
            end
            setup.Hs  = setup.Hs + correction_Hs;
        end
    
        % Here we can remove the CDF
        setup.cmip_diff = [];
        setup.Hs        = single(setup.Hs);
    end

    %% Loop over domains
    count_folder =0;
    for dd  = 1:2

        % Numbering used
        % 1. King
        % 2. Pierce
        % 3. Whatcom
        % 4. Snohohmish
        % 5. Skagit
        % Define model location
        numbers         = M.dbfdata(:,1);
        for nn = 1:length(numbers)
            numbers2(nn) = numbers{nn};
        end
        dd_wanted       = find(numbers2 == dd);
        name            = M.dbfdata{dd_wanted,2};
        destout_TMP     = [destout, num2str(dd, '%02.0f'), '_', name, filesep];
        inp             = sfincs_read_input([destout_TMP, 'sfincs.inp']);
        disp([' '])
        disp([' Started with ', num2str(dd), '-', name])

        %% Discharges
        % Get locations ready
        cd(destout_TMP)
        disp(['  working on discharge'])
        rivers          = csv2struct('rivers.info');
        conversion      = m_shaperead('p:\CoSMoS_PS\08_larger_domains\01_data\shapefiles\riverine_inflow_points');

        % Find these ID
        clear idfound
        possible_IDS    = conversion.dbfdata(:,1);
        USGS_ID         = conversion.dbfdata(:,4);
        for r1 = 1:length(rivers.id1)
            for r2 = 1:length(possible_IDS)
                idwanted                = find(rivers.id1(r1) == possible_IDS{r2});
                if ~isempty(idwanted)
                    idfound(r1) = USGS_ID{r2};
                end
            end
        end
        rivers.id1 = [];

        % Find data from Joost now
        if dd == 1

            % King County
            % IDs to be included (selected manually)
            % Green River at 20m (2040)
            clear ids_contour point
            id_also_wanted      = [2040];
            geojsonFile         = 'p:\CoSMoS_PS\08_larger_domains\01_data\20240801_discharges\King_gauges_contour';
            geoTable            = m_shaperead(geojsonFile);
            geoTable.dbfdata    = cell2mat(geoTable.dbfdata);
            geoTable.ncst       = cell2mat(geoTable.ncst);
            for geo = 1:length(id_also_wanted)
                ids_contour(geo) = find(geoTable.dbfdata(:,1) == id_also_wanted(geo));
            end
            xy_contour          = geoTable.ncst(ids_contour,:);
            for geo = 1:size(xy_contour,1)
                point(geo).x        = xy_contour(geo,1);
                point(geo).y        = xy_contour(geo,2);
            end
            sfincs_write_discharge_points('sfincs.src',point);

        elseif dd == 2

            % IDs to be included (selected manually)
            % Nisqually (3036), small local creek (5003), small creek near airport (2043)
            % Puyallulp south (2040), Puyallulp north (2039) => all manually
            % again
            clear ids_contour
            id_also_wanted      = [3036, 5003, 2043, 2040, 2039];
            geojsonFile         = 'p:\CoSMoS_PS\08_larger_domains\01_data\20240801_discharges\pierce_gauges_contour_adjusted';
            geoTable            = m_shaperead(geojsonFile);
            geoTable.dbfdata    = cell2mat(geoTable.dbfdata);
            geoTable.ncst       = cell2mat(geoTable.ncst);
            for geo = 1:length(id_also_wanted)
                ids_contour(geo) = find(geoTable.dbfdata(:,1) == id_also_wanted(geo));
            end
            xy_contour          = geoTable.ncst(ids_contour,:);
            for geo = 1:size(xy_contour,1)
                point(geo).x        = xy_contour(geo,1);
                point(geo).y        = xy_contour(geo,2);
            end
            sfincs_write_discharge_points('sfincs.src',point);
        end

        % Load data
        for yy = 1:length(years_wanted_db)

            % Define variable name
            fnc                                 = [dir_discharge, name, filesep, 'WFLOW_ERA5Diff_', num2str(years_wanted_db(yy)), '.nc'];
            disp([' ', num2str(years_wanted_db(yy))])

            % Setup the basics
            if yy == 1

                % Get coordinates
                clear discharges
                discharges.station              = nc_varget(fnc, 'station');
                discharges.time                 = nc_varget(fnc, 'time');
                discharges.discharge            = nc_varget(fnc, 'Q');
                discharges.cmip_diff            = nc_varget(fnc, 'cmip_diff');

            else

                % Get time and hs
                discharges.time                 = [discharges.time; nc_varget(fnc, 'time')];
                discharges.discharge            = [discharges.discharge; nc_varget(fnc, 'Q')];
                discharges.cmip_diff            = [discharges.cmip_diff nc_varget(fnc, 'cmip_diff')];

            end
        end

        % Convert time
        discharges.time  = double(discharges.time) + datenum(1900,1,1);

        % Use CMIP6 results and if so how?
        if CDF_correction == 1

            % Select member or determine mean
            if how_CDF == 0
                correction_Q = squeeze(mean(discharges.cmip_diff,1));
            else
                correction_Q = squeeze(discharges.cmip_diff(how_CDF, :, :));
            end
            discharges.discharge  = discharges.discharge  + correction_Q;
        end

        % And now select the one(s) we want
        for geo = 1:size(xy_contour,1)
            idwanted                = find(discharges.station == id_also_wanted(geo));
            discharges.q(:,geo)     = discharges.discharge(:,idwanted);
        end

        % Here we can remove the CDF, discharges again
        discharges.cmip_diff        = [];
        discharges.discharges       = [];
        discharges.q                = single(discharges.q);

        %% Water levels
        % Get boundary locations
        cd(destout_TMP)
        disp([' working on water levels'])
        sfincs_bnd      = load('sfincs.bnd');

        % Find data
        clear waterlevel tide
        cd(dir_wl_ERA5)
        cd(sprintf('%03d', SLRs(ss)*100))
        tide_dir        = [dir_wl_tide, filesep, sprintf('%03d', SLRs(ss)*100), filesep];
        listing         = dir('DFM*');

        % Check if we can simply read it as mat file
        f_waterlevel                        = [waterlevel_model_stored, name, '_waterlevel_SLR', sprintf('%03d', SLRs(ss)*100), '.mat'];
        if exist(f_waterlevel)
            load(f_waterlevel)
            wl_loaded   = 1;
            disp([ ' => water levels loaded']);
        else
            wl_loaded   = 0;
            disp([ ' => water levels need to be loaded - this takes a while']);
        end
        f_tide                              = [waterlevel_model_stored, name, '_', 'tide_SLR', sprintf('%03d', SLRs(ss)*100), '.mat'];
        if exist(f_tide)
            load(f_tide)
            tide_loaded = 1;
            disp([ ' => tide loaded']);
        else
            tide_loaded = 0;
            disp([ ' => tide need to be loaded - this takes a while']);
        end

        % If either of them is zero, we need to do this
        if (wl_loaded == 0)  | (tide_loaded == 0)

            % Looper the loop
            for nn = 1:length(listing)

                % Find the location we want
                year        = str2num(listing(nn).name(8:end-3));
                if nn == 1

                    % Get options
                    lon         = nc_varget(listing(nn).name, 'lon');
                    lat         = nc_varget(listing(nn).name, 'lat');
                    [x,y]       = convertCoordinates(lon,lat,'CS1.name','WGS 84','CS1.type','geo','CS2.name',cs.name,'CS2.type','xy');
                    names       = char2cell(nc_varget(listing(nn).name, 'station'));
                    bedlevel    = nc_varget(listing(nn).name, 'bedlevel')/10000;

                    % Find all IDS
                    for xx = 1:length(sfincs_bnd)
                        [index(xx), distance(xx), ~] = nearxy(x,y,sfincs_bnd(xx,1), sfincs_bnd(xx,2));
                    end

                    % Make nice looking array
                    waterlevel.id           = index;
                    waterlevel.zb           = bedlevel(index);
                    waterlevel.x            = x(index);
                    waterlevel.y            = y(index);
                    waterlevel.index        = index;

                    % Read reference time for water level
                    time_units              = ncreadatt(listing(nn).name, 'time', 'units');
                    time_parts              = strsplit(time_units, ' ');
                    reference_date          = time_parts{3};  % Get the date part
                    reference_time_wl       = datenum(datetime(reference_date, 'InputFormat', 'yyyy-MM-dd'));

                    % Get data
                    waterlevel_TMP          = nc_varget(listing(nn).name, 'waterlevel');
                    waterlevel.times        = double(nc_varget(listing(nn).name, 'time'))/60/24 + reference_time_wl;

                    % Make nice array
                    waterlevel.val          = double(waterlevel_TMP(:,index)/10000);
                    waterlevel.bedlevel     = bedlevel(index);

                    % Get tide data and make nice array
                    if tide_loaded == 0
                        
                        % Read reference time
                        time_units              = ncreadatt([tide_dir 'DFM_wl_', listing(nn).name(end-6:end)], 'time', 'units');
                        time_parts              = strsplit(time_units, ' ');
                        reference_date          = time_parts{3};  % Get the date part
                        reference_time_tide     = datenum(datetime(reference_date, 'InputFormat', 'yyyy-MM-dd'));

                        % Read rest
                        tide_TMP                = nc_varget([tide_dir 'DFM_wl_', listing(nn).name(end-6:end)], 'waterlevel');
                        tide.val                = double(tide_TMP(:,index)/10000);
                        tide.times              = double(nc_varget([tide_dir 'DFM_wl_', listing(nn).name(end-6:end)], 'time'))/60/24 + reference_time_tide;
                    end

                else

                    % Read reference time for water level
                    time_units              = ncreadatt(listing(nn).name, 'time', 'units');
                    time_parts              = strsplit(time_units, ' ');
                    reference_date          = time_parts{3};  % Get the date part
                    reference_time_wl       = datenum(datetime(reference_date, 'InputFormat', 'yyyy-MM-dd'));

                    % Get water level data and combine
                    waterlevel_TMP          = nc_varget(listing(nn).name, 'waterlevel');
                    waterlevel_TMP          = double(waterlevel_TMP/10000);
                    times_TMP               = double(nc_varget(listing(nn).name, 'time'))/60/24 + reference_time_wl;
                    waterlevel.val          = [waterlevel.val;              waterlevel_TMP(:,index);];
                    waterlevel.times        = [waterlevel.times;            times_TMP];

                    % Get tide data and make nice array
                    if tide_loaded == 0

                        % Read reference time
                        time_units              = ncreadatt([tide_dir 'DFM_wl_', listing(nn).name(end-6:end)], 'time', 'units');
                        time_parts              = strsplit(time_units, ' ');
                        reference_date          = time_parts{3};  % Get the date part
                        reference_time_tide     = datenum(datetime(reference_date, 'InputFormat', 'yyyy-MM-dd'));

                        % Read rest
                        tide_TMP                = nc_varget([tide_dir 'DFM_wl_', listing(nn).name(end-6:end)], 'waterlevel');
                        tide_TMP                = double(tide_TMP/10000);
                        times_TMP               = double(nc_varget([tide_dir 'DFM_wl_', listing(nn).name(end-6:end)], 'time'))/60/24 + reference_time_tide;
                        tide.val                = [tide.val;              tide_TMP(:,index);];
                        tide.times              = [tide.times;            times_TMP];
                    end
                end
            end

            % Save data to faster time next round
            waterlevel.val                      = single(waterlevel.val);
            save(f_waterlevel, 'waterlevel', '-v7.3')
            if tide_loaded == 0
                tide.val                            = single(tide.val);
                save(f_tide, 'tide', '-v7.3')
            end
        end

        % Load data for CDF
        if tide_only ~= 1
            clear cdf_wl
            failed = 0;
            disp([' '])
            disp([' working on water level corrections for SLR', sprintf('%03d', SLRs(ss)*100)])
            if CDF_correction == 1
                for yy = 1:length(years_wanted_db)
                    disp([' ', num2str(years_wanted_db(yy))])
                    for mm = 1:12
                        
                        % Define variable name
                        dir_wl_diff_TMP = [dir_wl_diff, filesep, sprintf('%03d', SLRs(ss)*100), filesep, 'ERA5wl_Diff_', num2str(years_wanted_db(yy)), '_', sprintf('%02d', mm), '.nc'];
                        cmip6           = nc_varget(dir_wl_diff_TMP, 'cmip6');
    
                        % Get value
                        value     = double(nc_varget(dir_wl_diff_TMP, 'cmip_diff'))/10000;
                        if how_CDF == 0
                            correction_wl = squeeze(mean(value,3));
                            correction_wl = correction_wl(:,waterlevel.index);
                        else
                            correction_wl = squeeze(value(:, waterlevel.index, how_CDF));
                        end
        
                        % Read time first seperatly 
                        CDFtime         = ncread(dir_wl_diff_TMP, 'time');
                        time_units      = ncreadatt(dir_wl_diff_TMP, 'time', 'units');
                        time_parts      = strsplit(time_units, ' ');
                        reference_date  = time_parts{3};  % Get the date part
                        reference_time  = datenum(datetime(reference_date, 'InputFormat', 'yyyy-MM-dd'));
                        CDFtime         = CDFtime/24/60 + reference_time;
    
                        if yy == 1 && mm == 1
                            
                            % Get ready
                            cdf_wl.station   = nc_varget(dir_wl_diff_TMP, 'station');
                            cdf_wl.time      = CDFtime;
                            cdf_wl.value     = correction_wl;
    
                        else
    
                            % Add to it
                            cdf_wl.time      = [cdf_wl.time;  CDFtime];
                            cdf_wl.value     = [cdf_wl.value; correction_wl];
    
                        end
                    end
                end
    
                % Do one correction to offset SLR again => seems to be double counting
                cdf_wl.value = cdf_wl.value - SLRs(ss);
            end
        end

        

        % Make water levels and time same length (i.e. shorten tide)
        clear year
        if length(tide.times) > length(waterlevel.times)
            idfind              = find(tide.times  >= waterlevel.times(1) & tide.times <= waterlevel.times(end));
            tide.times          = tide.times(idfind);
            tide.val            = tide.val(idfind,:);
        elseif length(tide.times) == length(waterlevel.times)
            % do nothing
        else
            disp('did this ever happen?')
            % the answer is yes for 100 of SLR tides seems incomplete
            return
        end

        % Potentially reduce it more so we only cover CDF time
        idfind              = find(tide.times  >= datenum(years_wanted_db(1),1,1) & tide.times < datenum(years_wanted_db(end)+1,1,1));
        tide.times          = tide.times(idfind);
        tide.val            = tide.val(idfind,:);
        waterlevel.times    = waterlevel.times(idfind);
        waterlevel.val      = waterlevel.val(idfind,:);

        % Add CDF (if needed)
        if tide_only ~= 1
            if CDF_correction == 1
                idfind_CDF          = find(cdf_wl.time  >= datenum(years_wanted_db(1),1,1) & cdf_wl.time < datenum(years_wanted_db(end)+1,1,1));
                waterlevel.val      = waterlevel.val + cdf_wl.value;
            end
        end
        
        % Is there some mean signal already there
        %mean(waterlevel.val(:,1))
        %mean(cdf_wl.value(:,1))
        %mean(tide.val(:,1))
        %figure; hold on; 
        %plot(waterlevel.val(:,1))
        %plot(tide.val(:,1), '--')
        %plot(cdf_wl.value(:,1))


        %% Generate synthetic years
        % clear a lot of variables
        % clearvars -except waterlevel tide years_wanted dd tspinup years_wanted cs M_river f_dis M setup setup_db discharges sfincs_bnd destout_TMP dd M destout destout_TMP
        % todo = check which ones i can safely remove

        % Based on tide and NTR
        disp([' Making the synthetic record']);
        [waterlevel.lon, waterlevel.lat]    = convertCoordinates(waterlevel.x, waterlevel.y,'CS2.name','WGS 84','CS2.type','geo','CS1.name','WGS 84 / UTM zone 10N','CS1.type','xy');

        % We need to thin this out since memory issues at Pierce
        max_size = 250; % randomly choosen, was 300 but with synthetic runs this didnt / hardly worked anymore
        if length(waterlevel.x) > max_size

            % Remove them randomly from the list
            remove_this_much                        = length(waterlevel.x)-max_size;
            indices_wanted                          = round(linspace(1, length(waterlevel.x), remove_this_much));

            % Remove them
            waterlevel.x(indices_wanted)            = [];
            waterlevel.y(indices_wanted)            = [];
            waterlevel.zb(indices_wanted)           = [];
            waterlevel.id(indices_wanted)           = [];
            waterlevel.val(:,indices_wanted)        = [];
            waterlevel.bedlevel(indices_wanted)     = [];
            waterlevel.lon(indices_wanted)          = [];
            waterlevel.lat(indices_wanted)          = [];
            tide.val(:,indices_wanted)              = [];
        end


        % Make nice looking array
        if tide_only ~= 1

            % Get relevant data ready
            clear index distance
            for xx = 1:length(waterlevel.x)
                [index(xx), distance(xx), ~] = nearxy(setup.x,setup.y,waterlevel.x(xx), waterlevel.y(xx));
            end

            clear setup_local
            setup_local.id           = index;
            setup_local.x            = setup.x(index);
            setup_local.y            = setup.y(index);
            setup_local.time         = setup.time;
            setup_local.Hs           = setup.Hs(:,index)';

            % Do synthetic step
            clear waterlevel_TMP tide_TMP times_TMP datetime_vector tide_vector NTR_vector time_stamp zs cdf_wl
            clear ans bzi idfind Hs_vector dishcharge_now q_vector value setup_vector time_wanted waterlevel_vector t discharge_now
            [datetime_vector, tide_vector, NTR_vector, time_stamp] = create_synthetic_timeseries6(waterlevel.times,waterlevel.val,waterlevel.lat, years_wanted, tide.val);

            % % Check 1 - is tide + NTR still the same? => no, but why not
            % % todo
            % figure; hold on;
            % plot(waterlevel.times, waterlevel.val(:,1) - tide.val(:,1))
            % plot(time_stamp(1:4000000), NTR_vector((1:4000000),1) , '--') 
            % 
            % figure; hold on;
            % plot(waterlevel.times, tide.val(:,1))
            % plot(time_stamp(1:4000000), tide_vector(1:4000000,1) , '--') 
            % 
            % % Check 2 - what is the 'skill' of nearest point for observation (so waterlevel.val was OK)
            % load('p:\CoSMoS_PS\08_larger_domains\01_data\20240625_retrieve_NOAA_waterlevels\co-ops-hourly-NAVD88.mat')
            % [index, distance, twoout] = nearxy(waterlevel.lon, waterlevel.lat,observations(2).x, observations(2).y) ;
            % figure; hold on;
            % plot(waterlevel.times,waterlevel.val(:,index))
            % plot(observations(2).datetime, observations(2).waterlevel)
            % plot(time_stamp(1:4000000),NTR_vector(1:4000000,index) + tide_vector(1:4000000,index), '--')
            % 
            % fm_to_obs   = interp1(waterlevel.times,waterlevel.val(:,index), observations(2).datetime);
            % sf_to_obs   = interp1(time_stamp(1:3000000),NTR_vector(1:3000000,index) + tide_vector(1:3000000,index), observations(2).datetime);
            % [stat]      = model_skill2(observations(2).waterlevel, fm_to_obs, fm_to_obs);
            % [stat2]     = model_skill2(observations(2).waterlevel, fm_to_obs, fm_to_obs);
            % 
            % % Check 3: is the tide the same?
            % coef_model1 = ut_solv(waterlevel.times(1:100000), double(tide.val(1:100000,index)), [],  47 , 'auto', 'LinCI', 'OLS', 'White');         
            % coef_model2 = ut_solv(datetime_vector2(1:100000), double(tide_vector(1:100000,index)'), [],  47 , 'auto', 'LinCI', 'OLS', 'White');         
            % 
            % % Check 4: CDFs => seems the same so that is good
            % figure; 
            % subplot(1,2,1); hold on;
            % h(1) = cdfplot2(tide.val(:,index)); 
            % h(2) = cdfplot2(tide_vector(:,index)); set(h(2), 'linestyle', '--')
            % subplot(1,2,2); hold on;
            % h(1) = cdfplot2(waterlevel.val(:,index)); 
            % h(2) = cdfplot2(tide_vector(:,index) + NTR_vector(:,index)); set(h(2), 'linestyle', '--')

            % Check what years are used - make bar chart
            time_stamp_check_wy                 = double(time_stamp);
            for years_included = 1:length(years_wanted_db)
                count_years(years_included) = length(time_stamp_check_wy(find( time_stamp_check_wy == datenum(years_wanted_db(years_included),10,1))));
            end
            close all
            Y = 29.7/3;   X = 21.0;                       
            xSize = X - 2*0.5;   ySize = Y - 2*0.5; % figure size on paper (width & height)
            hFig = figure; hold on;
            set(hFig, 'PaperUnits','centimeters');
            set(hFig, 'PaperSize',[X Y]);
            set(hFig, 'PaperPosition',[0.5 0.5 xSize ySize]);
            set(hFig, 'PaperOrientation','portrait');
            hbar = bar(years_wanted_db,count_years);
            figure_wanted = [destout_TMP filesep, 'distribution_', 'SY_SLR', sprintf('%03d', SLRs(ss)*100), '.png'];
            print('-dpng','-r300',figure_wanted); 
    
            % Remove all the input from water levels and tide since we dont need it anymore
            waterlevel.val                      = [];
            tide.val                            = [];
            waterlevel_vector                   = (tide_vector + NTR_vector);
            clear tide_vector NTR_vector
    
            % Compute associated discharges
            clear q_vector
            for r1 = 1:size(discharges.q,2)
                q_vector(:,r1) = interp1(discharges.time,discharges.q(:,r1),double(time_stamp));
                q_vector(:,r1) = naninterp_simple(q_vector(:,r1), 1, 'linear');
            end
    
            % Add setup to the water level vector
            for r1 = 1:length(setup_local.x)
                Hs_vector                       = interp1(setup_local.time,setup_local.Hs(r1,:),time_stamp);
                setup_vector                    = Hs_vector * Hs_to_setup;
                waterlevel_vector(:,r1)         = waterlevel_vector(:,r1) + setup_vector';
            end
        
            % Write years out - minus one because otherwise we have years + 1
            years_in_data               = unique(year(datetime_vector))-1;
            years_in_data               = years_in_data(2:end);


        else

            % So for the tide_only, things are easier
            datetime_vector             = tide.times';
            years_in_data               = unique(year(datetime_vector))-1;
            years_in_data               = years_in_data(1);
            waterlevel_vector           = double(tide.val);
            time_stamp                  = [];


            % Flavor 1 - make optional only running again MSL
            if flavor_tide_only == 1
                for steps = 1:size(waterlevel_vector,2)
    
                    % Flavor one - simply constant MSL
                    waterlevel_vector(:,steps) = mean(tide.val(:,steps));
    
                end

            elseif flavor_tide_only == 2

                % Flavor 2 - MHHW and MSL
                tic
                time_rounded        = round(tide.times);
                [unique_days, ~, day_indices] = unique(time_rounded); % Precompute day IDs
                
                % Preallocate MHHW
                MHHW                = NaN(1, size(tide.val, 2));
                MSL                 = MHHW;
    
                % Loop over time steps only
                for steps = 1:size(tide.val, 2)
    
                    % Preallocate daily max vector
                    highwaters  = accumarray(day_indices, waterlevel_vector(:,steps), [], @max, NaN);
                    
                    % Mean high water over all days
                    MHHW(steps) = mean(highwaters, 'omitnan');
                    MSL(steps)  = mean(waterlevel_vector(:,steps));
    
                    % Define sinusoid: amplitude = 1 m, period = 1 day → f = 1 cycle/day
                    amplitude       = MHHW(steps)  - MSL(steps);
                    period          = 1;                      % in days
                    f               = 1 / period;             % cycles per day
                    
                    % Create sinusoidal tide
                    tide_signal     = MSL(steps)  + amplitude * sin(2 * pi * f * tide.times);
                    waterlevel_vector(:,steps) = tide_signal;
                    
                    % Plot
                    %plot(tide.times, tide_signal)
                    %xlim([min(tide.times) min(tide.times)+1])
                    %xlabel('Time [days]')
                    %ylabel('Water Level [m]')
                    %title('1-meter Tide with 1-Day Period')
                end
                toc
            end

            
            % % Compute daily maximum water level
            % unique_days                 = unique(round(tide.times));
            % unique_highs_waterlevel                = zeros(size(unique_days));
            % unique_highs_waterlevel                = zeros(size(unique_days));
            % for days = 1:length(unique_days)
            %     idwanted                            = find(tide.times >= unique_days(days) & tide.times < unique_days(days)+1);
            %     unique_highs_tidal(days)            = nanmax(tide.val(idwanted,1));
            %     unique_highs_waterlevel(days)       = nanmax(waterlevel.val(idwanted,1));
            % end
            % [B,I] = sort(unique_highs_waterlevel, 'descend');
            % unique_days_sorted = datestr(unique_days(I));

            % Compute baseflow discharges
            clear q_vector
            for r1 = 1:size(discharges.q,2)
                q_vector(:,r1) = interp1(discharges.time,discharges.q(:,r1),double(datetime_vector));
                q_vector(:,r1) = double(quantile(q_vector(:,r1), 0.90));          % 90th quantile, 10% change exceeded
            end

        end

        %% Now we can write things out
        % Get model ready
        disp([' => writing model files']);

        for yy = 1:length(years_in_data)

            % Make folder
            destout_TMP2            = [destout_TMP, filesep, sprintf('%03d', SLRs(ss)*100), '\SY', sprintf('%03d', years_in_data(yy))];
            mkdir(destout_TMP2); disp(destout_TMP2)

            % Write mat file 
            if yy == 1
                mat_wanted = [destout_TMP filesep, 'marine_conditions', '_SLR', sprintf('%03d', SLRs(ss)*100), '.mat'];
                save(mat_wanted, 'datetime_vector', 'waterlevel_vector', 'time_stamp', '-v7.3')
            end

            % Get subset data
            inp.tref                    = datenum(years_in_data(yy),9,1);
            inp.tstart                  = datenum(years_in_data(yy),10,1)-tspinup;
            inp.tstop                   = datenum(years_in_data(yy)+1,10,1);
            time_wanted                 = find(datetime_vector >= inp.tstart & datetime_vector <= inp.tstop);
            waterlevels_now             = double(waterlevel_vector(time_wanted,:)); %  + SLRs(ss);
            discharge_now               = double(q_vector(time_wanted,:));

            % Write water levels
            t                           = [datetime_vector(time_wanted(1))-tspinup  datetime_vector(time_wanted)  datetime_vector(time_wanted(end))+tspinup];
            t                           = (t - inp.tref)*86400;     % in seconds
            zs                          = [ones(1,size(waterlevels_now,2),1)*-5; waterlevels_now; waterlevels_now(end,:)];

            % Write netcdf boundary for water levels
            bzi                         = zeros(size(zs));
            inp.netbndbzsbzifile        = 'sfincs_bndbzs.nc';
            formatOut                   = 'yyyy-mm-dd HH:MM:SS';
            refdate                     = datestr(inp.tref,formatOut);
            sfincs_write_netcdf_bndbzsbzifile([destout_TMP2, filesep, inp.netbndbzsbzifile], waterlevel.x', waterlevel.y', 0, 'WGS 84 | UTM 10N', refdate, t/60, zs, bzi) % since in minutes

            % Write streamflows (for time period wanted)
            t                           = [datetime_vector(time_wanted(1))-tspinup  datetime_vector(time_wanted)  datetime_vector(time_wanted(end))+tspinup];
            t                           = (t - inp.tref)*86400;     % in seconds
            q                           = [ones(1,size(discharge_now,2),1)*0; discharge_now; discharge_now(end,:)];
            for r1 = 1:size(discharges.q,2)
                q(:,r1) = naninterp_simple(q(:,r1), 2, 'linear');
            end
            sfincs_write_boundary_conditions([destout_TMP2 filesep, inp.disfile],t, q);

            %% Compare
            %figure; hold on;
            %plot(discharges.time, discharges.q(:,1))
            %plot(t/86400+datenum(1941,9,1),q(:,1))

            % Write input once more
            inp.netbndbzsbzifile    = [];
            inp.outputformat        = [];
            inp.bndfile             = 'sfincs.bnd';
            inp.bzsfile             = 'sfincs.bzs';
            inp.alpha               = 0.5;
            inp.theta               = 0.95;                                   % back to reasonable amounts
            inp.advection           = 1;
            inp.advlim              = 1.00;                                   % minor advective limiter
            inp.btfilter            = 600;                                   
            inp.stopdepth           = 50;                                     % increase with a bunch since Pierce didnt pass
            inp.nuvisc              = [];                                     % no viscosity; that only adds complexity
            inp.qinffile            = '../../sfincs.qinf';
            inp.precipfile          = 'sfincs.precip';
            inp.depfile             = '../../sfincs.dep';
            inp.mskfile             = '../../sfincs.msk';
            inp.indexfile           = '../../sfincs.ind';
            inp.srcfile             = '../../sfincs.src';
            inp.sbgfile             = '../../sfincs_subgrid.nc';
            inp.weirfile            = '../../sfincs.weir';
            inp.crsfile             = '../../sfincs.crs';
            inp.bzifile             = [];
            inp.bndfile             = [];
            inp.bzsfile             = [];
            inp.dtmapout            = 30*86400;
            inp.maxlev              = 999;
            inp.dtmax               = [];
            inp.dtmaxout            = 400*86400;                            % on purpose too big so we get one file
            inp.sbgfile             = '../../sfincs_subgrid.nc';
            inp.netbndbzsbzifile    = 'sfincs_bndbzs.nc';
            inp.twet_threshold      = 0.10;
            inp.storevelmax         = 1;
            inp.storefluxmax        = 1;
            inp.outputformat        = 'net';
            inp.crsfile             = []; %'../sfincs.crs';
            inp.obsfile             = '../../sfincs.obs';
            sfincs_write_input([destout_TMP2 filesep, 'sfincs.inp'],inp);

            % Write dummy precip (with zeros)
            time_vector = [-94732800 94732800];
            rain_vector = zeros(size(time_vector));
            fileID = fopen([destout_TMP2 filesep, 'sfincs.precip'], 'w');
            for i = 1:length(time_vector)
                fprintf(fileID, '%d %d\n', time_vector(i), rain_vector(i));
            end
            fclose(fileID);
            
            % Redo boundary to account for NaNs
            count_fixes_NaN = 0;
            fnc         = [destout_TMP2, filesep, inp.netbndbzsbzifile];
            zs          = nc_varget(fnc, 'zs');
            for nn = 1:size(zs,2)
                zs_row      = zs(:,nn);
                if ~isempty(find(isnan(zs_row)))
                    zs_row = naninterp_simple(zs_row, 2, 'linear');
                    if ~isempty(find(isnan(zs_row)))
                        % this shouldnt happen
                    end
                    count_fixes_NaN  = count_fixes_NaN+1;
                    zs(:,nn) = zs_row;
                end
            end
            ncwrite(fnc, 'zs', zs');      % Overwrite 'zs' variable with new values
            disp([' => fixed ', num2str(count_fixes_NaN), ' NaN in time series'])
        end
    end
end
