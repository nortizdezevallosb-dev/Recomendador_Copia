#!/bin/bash
until grep -q " fin" /home/datalab/.ioc_estado/analisis/llenado_hist.log; do sleep 60; done
/usr/local/.pyenv/versions/3.11.17/bin/python /home/datalab/.ioc_estado/analisis/bt_peso2.py /home/datalab/.ioc_estado/analisis/.tok_bt.json
