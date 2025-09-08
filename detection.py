from pathlib import Path

from utils import download_catalogues, plot_candidates, find_asteroids, detect_candidates, plot_segments, \
    identify_clusters, analyse_clusters, output_coords, analyse_segments, make_gif, plot_lines, extract_catalogues, \
    filter_by_limits, filter_movers

from loguru import logger

class Detection():
    def __init__(self, in_dir, reqnum=None):
        self.catfiles = None
        self.candidates = None
        self.segments = None
        self.success = False
        self.maxvals = None
        self.movers = []
        if reqnum:
            self.catfiles = download_catalogues(reqnum)
        if in_dir:
            self.in_dir = Path(in_dir)
            self.catfiles = list((self.in_dir).glob('*.fits.fz'))
        else:
            self.in_dir = Path('.')

    def run(self, plot=False, gif=False):
        self.find_movers(plot)
        if self.segments:
            self.analyse_segments(plot)
            self.outputs(plot, gif)
        else:
            print("\033[93m No moving objects found \033[0m")
            logger.info("No moving objects found")

    def find_movers(self, plot=False):
        self.candidates, self.maxvals = detect_candidates(self.catfiles, TRAVEL_MIN=5, SNR_MIN=5,FLUX_MAX=5000000)
        if plot:
            plot_candidates(self.candidates, self.in_dir)
        self.segments = find_asteroids(self.candidates)

    def analyse_segments(self, plot=False):
        logger.info("There are enough sources to attempt to find a moving target")
        # Plot all of the potential moving body paths
        if plot:
            plot_segments(self.segments, self.in_dir)
        # Perform regression first and only use K-means if there is a high dispersion
        coef = analyse_segments(self.segments, self.maxvals, in_dir=self.in_dir)
        if coef[1][0] > 1:
            logger.info("Possibly multiple moving objects")
            clusters, indices = identify_clusters(self.segments)
            self.movers = analyse_clusters(clusters, indices, self.segments, self.maxvals, in_dir=self.in_dir)
        else:
            data = {'fit': coef, 'points': self.segments}
            self.movers.append(data)
            logger.info("\033[92m Moving objects found \033[0m")

    def outputs(self, plot=False, gif=False):
        if plot:
            for ind, mover in enumerate(self.movers):
                plot_lines(mover, self.in_dir, ind)
                if gif:
                    self.make_gif(mover['points'], filename=f"mover_{ind}.gif")
        output_coords(self.segments)
        self.success = True
    
    def make_gif(self, frames, filename):
        logger.info("Making animation for moving objects")
        make_gif(frames, filename, self.in_dir)

    def debug_tmp(self):
        catalogues, self.maxvals = extract_catalogues(catfiles, xmax, ymax)
        filter_by_limits(catalogues, TRAVEL_MIN=5, SNR_MIN=5)

