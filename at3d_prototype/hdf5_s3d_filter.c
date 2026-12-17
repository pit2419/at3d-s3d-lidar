/*
 * Native HDF5 chunk filter using the S3D fast/balanced Blosc2 backend.
 *
 * HDF5 never sees the S3D V1 header here: HDF5 itself stores the filter id,
 * chunk shape and cd_values.  cd_values[0] is the element size passed by the
 * writer; cd_values[1] selects 0=SHUFFLE or 1=BITSHUFFLE.
 *
 * Build on Windows/MinGW:
 *   gcc -shared -O2 -o s3d_hdf5_filter.dll hdf5_s3d_filter.c \
 *       -I tools/hdf5src/hdf5-hdf5_2.0.0/src \
 *       -I tools/hdf5src/build-config/src \
 *       -I <blosc2>/include \
 *       -L tools/hdf5_import -lhdf5 -L tools/blosc2_import -lblosc2
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "H5PLextern.h"
#include "blosc2.h"

#define S3D_HDF5_FILTER_ID 32001

static size_t s3d_filter(unsigned int flags, size_t cd_nelmts,
                         const unsigned int *cd_values, size_t nbytes,
                         size_t *buf_size, void **buf);

const H5Z_class2_t S3D_FILTER_INFO[1] = {{
    H5Z_CLASS_T_VERS,
    S3D_HDF5_FILTER_ID,
    1,
    1,
    "S3D fast/balanced (Blosc2)",
    NULL,
    NULL,
    s3d_filter,
}};

H5PL_type_t
H5PLget_plugin_type(void)
{
    return H5PL_TYPE_FILTER;
}

const void *
H5PLget_plugin_info(void)
{
    return S3D_FILTER_INFO;
}

static size_t
s3d_filter(unsigned int flags, size_t cd_nelmts, const unsigned int *cd_values,
           size_t nbytes, size_t *buf_size, void **buf)
{
    (void)buf_size;
    if (nbytes > (size_t)INT32_MAX)
        return 0;
    if (flags & H5Z_FLAG_REVERSE) {
        int32_t raw_size = 0, compressed_size = 0, block_size = 0;
        void *out = NULL;
        int decoded;
        if (blosc2_cbuffer_sizes(*buf, &raw_size, &compressed_size, &block_size) < 0)
            return 0;
        if (raw_size <= 0)
            return 0;
        out = H5allocate_memory((size_t)raw_size, 0);
        if (out == NULL)
            return 0;
        decoded = blosc2_decompress(*buf, (int32_t)nbytes, out, raw_size);
        if (decoded != raw_size) {
            H5free_memory(out);
            return 0;
        }
        H5free_memory(*buf);
        *buf = out;
        *buf_size = (size_t)raw_size;
        return (size_t)raw_size;
    }
    else {
        unsigned int typesize = (cd_nelmts > 0 && cd_values[0] > 0) ? cd_values[0] : 1;
        unsigned int mode = (cd_nelmts > 1) ? cd_values[1] : 0;
        int32_t out_cap = (int32_t)nbytes + BLOSC2_MAX_OVERHEAD;
        void *out = H5allocate_memory((size_t)out_cap, 0);
        blosc2_cparams cparams = BLOSC2_CPARAMS_DEFAULTS;
        blosc2_context *ctx;
        int cbytes;
        if (out == NULL)
            return 0;
        cparams.compcode = BLOSC_ZSTD;
        cparams.compcode_meta = 0;
        cparams.clevel = 3;
        cparams.typesize = (int32_t)typesize;
        cparams.nthreads = 1;
        cparams.filters[0] = (mode == 1) ? BLOSC_BITSHUFFLE : BLOSC_SHUFFLE;
        ctx = blosc2_create_cctx(cparams);
        if (ctx == NULL) {
            H5free_memory(out);
            return 0;
        }
        cbytes = blosc2_compress_ctx(ctx, *buf, (int32_t)nbytes, out, out_cap);
        blosc2_free_ctx(ctx);
        if (cbytes <= 0) {
            H5free_memory(out);
            return 0;
        }
        H5free_memory(*buf);
        *buf = out;
        *buf_size = (size_t)cbytes;
        return (size_t)cbytes;
    }
}
