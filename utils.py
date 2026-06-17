from astropy import wcs
from astropy.io import fits
from astropy.coordinates import SkyCoord
from astropy import units as u
from datetime import datetime
from fits_align.ident import make_transforms
from fits2image.scaling import auto_scale
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
from sklearn.cluster import KMeans
import glob
import itertools as it
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from tabulate import tabulate

from loguru import logger

valid_site_codes = { 'ELP-DOMA-1M0A' : 'V37',
                     'ELP-DOMB-1M0A' : 'V39',
                     'LSC-DOMA-1M0A' : 'W85',
                     'LSC-DOMB-1M0A' : 'W86',
                     'LSC-DOMC-1M0A' : 'W87',
                     'CPT-DOMA-1M0A' : 'K91',
                     'CPT-DOMB-1M0A' : 'K92',
                     'CPT-DOMC-1M0A' : 'K93',
                     'COJ-DOMA-1M0A' : 'Q63',
                     'COJ-DOMB-1M0A' : 'Q64',
                     'OGG-CLMA-2M0A' : 'F65',
                     'COJ-CLMA-2M0A' : 'E10',
                     'TFN-DOMA-1M0A' : 'Z31',
                     'TFN-DOMB-1M0A' : 'Z24',
                     'TFN-AQWA-0M4A' : 'Z21',
                     'TFN-AQWA-0M4B' : 'Z17',
                     'COJ-CLMA-0M4A' : 'Q58',
                     'COJ-CLMA-0M4B' : 'Q59',
                     'OGG-CLMA-0M4B' : 'T04',
                     'OGG-CLMA-0M4C' : 'T03',
                     'LSC-AQWA-0M4A' : 'W89',
                     'LSC-AQWB-0M4A' : 'W79',
                     'ELP-AQWA-0M4A' : 'V38',
                     'CPT-AQWA-0M4A' : 'L09',
                     'SQA-DOMA-0M8A' : 'G51'}


def detect_candidates(catfiles,
                      FWHM_MIN=1,
                      FWHM_COEFFICIENT=2.5,
                      FLUX_MAX=500000,
                      FLAG_MAX=31,
                      ELONGATION_MAX=1.8,
                      SNR_MIN=5,
                      TRAVEL_MIN=2,
                      xmax=0,
                      ymax=0):

    '''
    Eliminates the sources, that do not satisfy the given criteria, from source catalogue in FITS extension.

    @param FWHM_MIN: Minimum FWHM for the candidate objects.
    @type FWHM_MIN: float
    @param FWHM_COEFFICIENT: FWHM coefficient.
    @type FWHM_COEFFICIENT: float
    @param FLUX_MAX: Maximum flux for the candidate objects.
    @type FLUX_MAX: float
    @param ELONGATION_MAX: Maximum ellipticity for the candidate objects.
    @param FLAG_MAX: Maximum number of sum of FLAG values.
    @type FLAG_MAX: int
    @type ELONGATION_MAX: float
    @param SNR_MIN: Minimum SNR_MIN for the candidate objects.
    @type SNR_MIN: float
    @param TRAVEL_MIN: Minimum travel distance between two images for a moving object.
    @type TRAVEL_MIN: float
    @param xmax: Size of image in x
    @type xmax: int
    @param ymax: Size of image in y
    @type ymax: int
    '''

    # Transform the x,y coords in the catalog files
    identifications = make_transforms(catfiles[0], catfiles[1:])
    catalogues, maxvals = align_sources(catfiles, identifications, xmax=0, ymax=0)

    # Create a complete data frame with all sources in
    completeDF = pd.concat(catalogues, ignore_index=True)

    FWHM_MAX = np.mean(completeDF.fwhm) * FWHM_COEFFICIENT
    # completeDF = pd.DataFrame.from_records(completeDF, columns=COLUMNS)
    completeDF = filter_candidates(completeDF, FLAG_MAX, FWHM_MAX, FWHM_MIN, FLUX_MAX, SNR_MIN, ELONGATION_MAX)
    candidate_list = []

    for catalogDF in catalogues:

        catalogDF = filter_candidates(catalogDF, FLAG_MAX, FWHM_MAX, FWHM_MIN, FLUX_MAX, SNR_MIN, ELONGATION_MAX)

        candidates = []
        for i in range(len(catalogDF.x)):
            travel = completeDF[(completeDF.x - catalogDF.x[i])**2 +
                           (completeDF.y - catalogDF.y[i])**2 <=
                           TRAVEL_MIN ** 2]
            if len(travel) < 2:
                candidates.append(catalogDF.iloc[i])
        candidates = pd.DataFrame.from_records(candidates)
        if not candidates.empty:
            # only add candidate list is there are some left
            candidate_list.append(candidates)

    return candidate_list, maxvals

def calculate_obs_midpoint(header):
    # Calculate midpoint of observation
    startDate = datetime.strptime(header['BLKSDATE'],"%Y-%m-%dT%H:%M:%S")
    duration = datetime.strptime(header['BLKEDATE'],"%Y-%m-%dT%H:%M:%S") - startDate
    obsTime = startDate + duration/2
    obsTime = obsTime.strftime("%Y-%m-%dT%H:%M:%S")
    return obsTime

def align_sources(catfiles, identifications, xmax=0, ymax=0):
    # Use the alignment matrix to reproject the source x,ycoordinates but not the image data
    catalogues = []
    for i, catfile in enumerate(catfiles):
        with fits.open(catfile) as hdul:
            hdr = hdul['SCI'].header

            data = pd.DataFrame.from_records(hdul['CAT'].data)
            data_qa = data[np.isnan(data['fwhm'])].count()
            if data_qa['fwhm'] == 0 and (data_qa['fwhm'] != data_qa['x']):
                logger.warning(f'Some FWHM data in {catfile} in NaN')
            if not {'x','y'}.issubset(data.columns):
                logger.debug(f'No sources in {catfile}')
                continue
            if not {'ra','dec'}.issubset(data.columns):
                logger.debug(f'No RA/DEC in {catfile}')
                ra, dec = lookup_coords(hdr, data['x'], data['y'])
                data['ra'] = ra
                data['dec'] = dec
                logger.debug('Added RA/DEC to catalogue')
            data['file'] = catfile
            # Store date and calculate midpoint of observation
            data['date'] = datetime.strptime(hdr['DATE-OBS'], '%Y-%m-%dT%H:%M:%S.%f')
            data['middate'] = calculate_obs_midpoint(hdr)
            
            # Look up MPC site code
            lco_site_code = f"{hdr['SITEID']}-{hdr['ENCID']}-{hdr['TELID']}".upper()
            mpc_site_code = valid_site_codes.get(lco_site_code, '')
            
            if {'NAXIS1','NAXIS2'}.issubset(hdr.keys()):
                maxvals = (hdr['NAXIS1'], hdr['NAXIS2'])
            else:
                maxvals = (xmax, ymax)
            if i != 0:
                (matrix, offset) = identifications[i-1].trans.matrixform()
                newcoords = np.dot(data[['x','y']], matrix) + offset
                (x,y) = np.transpose(newcoords)
                data.update({'x':x, 'y':y})
            catalogues.append(data)
    return catalogues, maxvals

def filter_candidates(catalog, FLAG_MAX, FWHM_MAX, FWHM_MIN, FLUX_MAX, SNR_MIN, ELONGATION_MAX):
    COLUMNS = ['flag', 'x', 'y', 'flux', 'background', 'ra','dec','file', 'date' , 'fwhm', 'ellipticity',
               'fluxerr']
    catalog = catalog[
        (catalog.flag <= FLAG_MAX) &
        (catalog.fwhm <= FWHM_MAX) &
        (catalog.fwhm >= FWHM_MIN) &
        (catalog.flux <= FLUX_MAX) &
        (catalog.flux > catalog.background) &
        (catalog.flux / catalog.fluxerr > SNR_MIN) &
        (catalog.ellipticity <= ELONGATION_MAX)]

    catalog = catalog[COLUMNS[:9]].reset_index(drop=True)
    return catalog

def calculate_speed(start, end):
    # Calculate the speed of an object in arcseconds per second
    p1 = SkyCoord(start[4]*u.deg, start[5]*u.deg, frame='icrs')
    p2 = SkyCoord(end[4]*u.deg, end[5]*u.deg, frame='icrs')
    distance = p1.separation(p2).value*3600
    dt = end[6] - start[6]
    return distance/dt.total_seconds()

def distance(p1, p2):
    return np.sqrt((p2[1] - p1[1])**2 + (p2[2] - p1[2])**2)

def is_close(p1, p2, dmax):
    return distance(p1, p2) <= dmax

def lookup_coords(sciheader,x,y):
    w = wcs.WCS(sciheader)
    ra, dec = w.wcs_pix2world(x, y, 1)
    return ra, dec

def reject_outliers(data, maxvals):
    logger.debug("Rejecting outliers")
    logger.debug(f"Starting with {len(data)} candidates")
    xmax = maxvals[0]-50
    ymax = maxvals[1]-50
    # not numpy array so can't use the following
    # data[data[:,0]<xmax][data[:,1]<ymax][data[:,1]>100][data[:,2]>100]
    for d in data:
        if d[0] > xmax or d[0] < 50 or d[1] > ymax or d[1] < 50:
            data.remove(d)
    logger.debug(f"{len(data)} candidates left after removing outliers")
    return data

def find_asteroids(candidates):
    segments = []

    # Find all possible permutations of the frames/images
    for a,b in it.permutations(candidates, 2):
        # All combinations of points in image pairs
        for x, y in it.product(a.values,b.values):
            if is_close(x,y,dmax=10):
                segments.append(tuple(x[1:]))

    # Remove duplications and sort by x coord
    segments = set(segments)
    segments = sorted(segments, key=lambda tup: tup[7])
    return segments

def plot_lines(mover, in_dir='', ind=0):

    coef = mover['fit']
    seg = list(map(list, zip(*mover['points'])))
    x = seg[0]
    y = seg[1]
    dates = seg[7]

    poly1d_fn = np.poly1d(coef[0])
    # Plot the lines
    fig, ax = plt.subplots()
    start = dates[0]
    ax.set_title(f'Candidate object path - {start.isoformat()}')
    ax.plot(x,y, 'o', x, poly1d_fn(x), '--k')
    # ax.scatter(x, y)
    for i, txt in enumerate(dates):
        dt = (start - txt).total_seconds()
        ax.annotate(dt, (x[i], y[i]))
    # plt.show()
    fig.savefig(in_dir / f'candidate-{ind}.png', dpi=fig.dpi)
    return

def cut_out_image(data,x,y):
    x1, x2 = max(0, x-200), x+200
    y1, y2 = max(0, y-200), y+200
    return data[y1:y2, x1:x2]

def make_gif(segments, filename='mover.gif', in_dir=''):
    images = []

    x = int(segments[0][0])
    y = int(segments[0][1])
    for stats in segments:
        data = auto_scale(path_to_frame=stats[6])
        data = cut_out_image(data, x, y)

        im = Image.fromarray(data.astype(np.uint8))
        draw = ImageDraw.Draw(im)
        draw.text((40,40),stats[7].isoformat(), fill='white', font_size=16)
        draw.circle((200,200), radius=40, outline ='red', width=5)
        images.append(im)
        images[0].save( in_dir / filename, save_all=True, append_images=images[1:], duration=500, loop=0)
    return

def plot_candidates(candidates, in_dir=''):
    fig, ax = plt.subplots()
    for c in candidates:
        ax.scatter(c.x, c.y, marker='.', label=c.file[0])

    ax.set_title('Sources after co-location subtraction')
    ax.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
    fig.savefig(in_dir / 'candidates.png')

def plot_segments(segments, in_dir=''):
    fig, ax = plt.subplots()
    tmp = list(zip(*segments))
    if len(tmp) < 2:
        logger.debug('Not enough data points')
        return
    x = tmp[0]
    y = tmp[1]
    ax.scatter(x, y, marker='.')
    ax.set_title('Raw plot of all moving candidates')
    fig.savefig(in_dir / 'segments.png')

def identify_clusters(segments, plot=False):
    logger.info("Identifying clusters in the data")
    X = np.array([np.array([x[0],x[1]]) for x in segments])
    model = KMeans(n_clusters=2, n_init=10)
    model.fit(X)
    # assign a cluster to each example
    clusterid = model.predict(X)
    # retrieve unique clusters
    clusters = np.unique(clusterid)
    # create scatter plot for samples from each cluster
    for cluster in clusters:
        # get row indexes for samples with this cluster
        row_ix = np.where(clusterid == cluster)
        # create scatter of these samples
        if plot:
            plt.scatter(X[row_ix, 0], X[row_ix, 1])
    # show the plot
    if plot:
        plt.show()
    logger.debug(f"KMeans iterations: {model.n_iter_}")
    return clusters, clusterid

def analyse_clusters(clusters, clusterid, segments, maxvals, in_dir=''):
    logger.info(f"Analysing {len(clusters)} clusters of points")
    clusterlist = []
    for ind, cluster in enumerate(clusters):
        cseg = []
        for i in range(len(clusterid)):
            if cluster == clusterid[i]:
                cseg.append(segments[i])
        coef = analyse_segments(cseg, maxvals)
        tmp = list(zip(*cseg))
        clusterlist.append({'fit': coef, 'points': cseg})
        print(cluster)
    return clusterlist

def analyse_segments(segments, maxvals, in_dir=''): 
    segments = reject_outliers(segments, maxvals)
    # Prepare for graphing
    seg = list(map(list, zip(*segments)))
    x = seg[0]
    y = seg[1]
    coef = np.polyfit(x,y,1, full=True)
    if coef[1].size > 0:
        logger.debug(f"y = {coef[0][0]} x + {coef[0][1]}, residual={coef[1][0]}")
    return coef

def mpc_ades_format(sources):
    data_table.enable_dataframe_formatter()
    display(sources)
    return

def download_catalogues(request_number):
        logger.info('Downloading source measurements')
        API_URL = 'http://archive-api.lco.global/frame-catalog/{}/catalog'
        REQUEST_API = 'https://archive-api.lco.global/frames/?request_id={}&start=2014-01-01&reduction_level=91'
        token = '4e848389b809061d2bda397fca571cbc0e4a420f'

        HEADERS = {'Authorization': f'Token {token}'}

        # Find the frame numbers for this request
        resp = requests.get(REQUEST_API.format(request_number), headers=HEADERS)
        num_frames = resp.json()['count']
        logger.debug(f"Found {num_frames} results for {request_number}")

        catfiles = []

        if num_frames > 0:
            logger.debug('Downloading files')

            for ii, frame in enumerate(resp.json()['results']):
                filename = f"{frame['id']}.fits"
                # Get catalogue for each frame
                cat = requests.get(API_URL.format(frame['id']), headers=HEADERS)
                with fits.open(BytesIO(cat.content)) as hdul:
                    hdul.writeto(filename, overwrite=True)
                catfiles.append(filename)
        logger.debug("Created photometry files")
        return catfiles

def output_coords(segments):
    headers = ['x', 'y', 'flux', 'background', 'ra','dec','file', 'date' ]
    print(tabulate(segments, headers=headers))
    return
