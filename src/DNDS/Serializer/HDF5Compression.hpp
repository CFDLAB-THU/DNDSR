#pragma once

#include <hdf5.h>
#include <string_view>

namespace DNDS::Serializer
{
    /// One resolved, lossless HDF5 dataset filter.
    struct HDF5Compression
    {
        static constexpr H5Z_filter_t invalidFilter = -1;
        static constexpr H5Z_filter_t bitshuffleFilter = 32008;
        static constexpr H5Z_filter_t zstdFilter = 32015;
        static constexpr int defaultChunkSize = 65536;
        H5Z_filter_t filter = H5Z_FILTER_NONE;
        int level = 1;

        HDF5Compression() = default;
        HDF5Compression(int deflate, bool bitshuffleLZ4 = false, std::string_view name = "none", int selectedLevel = 1)
            : level(selectedLevel)
        {
            if (deflate < 0 || deflate > 9 || (deflate > 0 && bitshuffleLZ4) ||
                (name != "none" && (deflate > 0 || bitshuffleLZ4)))
                filter = invalidFilter;
            else if (name == "none")
            {
                if (deflate > 0)
                {
                    filter = H5Z_FILTER_DEFLATE;
                    level = deflate;
                }
                else if (bitshuffleLZ4)
                    filter = bitshuffleFilter;
            }
            else if (name == "deflate")
                filter = H5Z_FILTER_DEFLATE;
            else if (name == "bitshuffleLZ4")
                filter = bitshuffleFilter;
            else if (name == "zstd")
                filter = zstdFilter;
            else
                filter = invalidFilter;
        }

        bool Enabled() const { return filter != H5Z_FILTER_NONE; }
        bool Valid() const
        {
            return filter != invalidFilter && level >= 1 && level <= (filter == H5Z_FILTER_DEFLATE ? 9 : 22);
        }
        static bool CanEncode(H5Z_filter_t filter)
        {
            unsigned int capabilities = 0;
            return H5Zfilter_avail(filter) > 0 &&
                   H5Zget_filter_info(filter, &capabilities) >= 0 &&
                   (capabilities & H5Z_FILTER_CONFIG_ENCODE_ENABLED) != 0;
        }

        herr_t Apply(hid_t creation) const
        {
            if (filter == bitshuffleFilter)
            {
                const unsigned int options[]{0, 2}; // Default block length and LZ4 codec (Bitshuffle filter 32008).
                return H5Pset_filter(creation, bitshuffleFilter, H5Z_FLAG_MANDATORY, 2, options);
            }
            if (filter == zstdFilter)
            {
                const auto option = static_cast<unsigned int>(level);
                return H5Pset_filter(creation, filter, H5Z_FLAG_MANDATORY, 1, &option);
            }
            if (filter == H5Z_FILTER_DEFLATE)
                return H5Pset_deflate(creation, level);
            return 0;
        }
    };
}
