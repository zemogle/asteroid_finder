from datetime import datetime

def format_psv_file(header, measurements):

    tbl_fmt = '%-7s|%-11s|%-8s|%-4s|%-4s|%-23s|%-11s|%-11s|%-8s|%-5s|%-4s|%-8s|%-5s|%-s'
    tbl_hdr = tbl_fmt % ('permID ', 'provID', 'trkSub  ', 'mode', 'stn', 'obsTime', \
        'ra'.ljust(11), 'dec'.ljust(11), 'astCat', 'mag', 'band', 'photCat', 'notes', 'remarks')
    
    for measurement in measurements:
        psv_line_values(header['OBJECT'], measurement)

    return

def psv_padding(s, l, dpos=0):
        sp = s.split('.')
        if len(sp) == 1:  # No decimal point
            sleft = s
            sright = ''
        elif len(sp) == 2:  # has decimal point
            (sleft, sright) = sp
        else:
            raise RuntimeError('Illegal string for decimal justification: {}'.format(s))

        # now re-pack with width
        leftpad = dpos - 1 - len(sleft)

        # figure out dpos extension
        if leftpad < 0:  # <n> needs adjusting
            ndpos = dpos - leftpad
            dpos = ndpos
        rightpad = (l - dpos) - len(sright)
        if (len(s) > 0) and (s[-1] == '.'):  # trailing decimal point adjustment
            sleft = s
            rightpad -= 1

        # works for negative values of leftpad and rightpad
        # adding no characters
        if sright:  # don't add '.' if sright is ''
            retval = leftpad * ' ' + sleft + '.' + sright + rightpad * ' '
        else:
            rightpad += 1
            retval = leftpad * ' ' + sleft + rightpad * ' '
        return retval, len(retval), dpos

def psv_line_values(objectname, catalogue):
    # Define the format of the ADES line    
    tbl_fmt     = '%7s|%-11s|%8s|%4s|%-4s|%-23s|%11s|%11s|%8s|%-5s|%4s|%8s|%-5s|%-s'

    # Generate names needed in ADES line
    body = objectname
    if len(body) > 4 and body[0:4].isdigit():
        provisional_name = body
        body_name = ''
    else:
        body_name = body
        provisional_name = ''
    tracklet_name = ''
    obs_type = 'CCD'
    remarks = ''


    # Format ra and dec in ADES format
    prec = 6
    fmt_ra = "{ra:.{prec}f}".format(prec=prec, ra=catalogue['ra'])
    fmt_ra, width, dpos = psv_padding(fmt_ra, 11, 4)

    fmt_dec = "{dec:.{prec}f}".format(prec=prec, dec=catalogue['dec'])
    fmt_dec, width, dpos = psv_padding(fmt_dec, 11, 4)
    fmt_filter = " "

    fmt_mag = " "*5
    phot_catalog_code = " "

    flags = ''
    ast_catalog_code = 'GAIA-DR2'

    return tbl_fmt % (body_name, provisional_name, tracklet_name, obs_type, mpc_site_code, \
            obsTime, fmt_ra, fmt_dec, ast_catalog_code,\
            fmt_mag, fmt_filter, phot_catalog_code, flags, remarks)