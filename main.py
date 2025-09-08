from detection import Detection
from loguru import logger
import sys
import click

logger.remove(0)
logger.add(sys.stderr, format="{time:HH:mm:ss} | {message}", colorize=True)

@click.command()
@click.option('--plot', '-p', is_flag=True)
@click.option('--gif', '-g', is_flag=True)
@click.option('--in_dir', '-i', help='Input folder')
@click.option('--reqnum', '-r', help='Request number')
def main(plot, gif, in_dir, reqnum):
    logger.info("Starting detection")
    det = Detection(in_dir, reqnum)
    det.run(plot, gif)

    logger.info("Detection complete")

if __name__ == '__main__':
    main()