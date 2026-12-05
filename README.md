# Scripts to use Gaia DR4 data for astrophotography

Three Python scripts:

* gaia_dr4_binaries.py : search for resolved binary stars from Gaia DR4 for a given magnitude range, delta magnitude range, 
and angular separation range. If input FITS file is provided, the search will only be carried out within that image. A Siril 
annotation CSV file is produced. This script can be used to test the resolution limit of your images, in particularly after using 
deconvolution plugins such as BlurXTerminator.

* gaia_dr4_stars.py : search for all Gaia DR4 stars within a given FITS image, for a given range of amplitudes. This can be used
to find the limiting star magnitudes in your images. For example, after applying deconvolution with BlurXTerminator.

* crossmatch_stars.py : cross-matches the Gaia stars for your image (see the previous script) with stars found
in your image using ASTAP program. Computes both the faintest stars magnitude down to a specified completeness fraction,
and the faintest stars magnitude limited by false positives fraction.


Installing the pre-requisites:

```
pip install astroquery astropy numpy astropy-healpix

```

Each script has a detailed help section.

To find stars using ASTAP, run the command

```
astap_cli.exe -f my_image.fit -extract2 7
```


