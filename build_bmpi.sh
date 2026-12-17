#!/bin/sh
cd "$(dirname "$0")" && cat bmpi_src/1_api.h bmpi_src/2_core.h bmpi_src/3_p2p.h bmpi_src/4_coll.h bmpi_src/5_rma_io.h > assets/bmpi/mpi.h
