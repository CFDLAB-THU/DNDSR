#include "DNDS/Serializer/SerializerH5.hpp"
#include <algorithm>
#include <string>
#include <fmt/core.h>
#include "DNDS/Serializer/HDF5.hpp"

namespace DNDS::Serializer
{
#define H5CHECK_Set DNDS_assert_info(herr >= 0, "H5 setting err")
#define H5CHECK_Close DNDS_assert_info(herr >= 0, "H5 closing err")
#define H5CHECK_Iter DNDS_assert_info(herr >= 0, "H5 iteration err")
    /**
     * @brief returns good path and if the path is absolute
     */
    static bool processPath(std::vector<std::string> &pth)
    {
        bool ifAbs = pth.empty() || pth[0].empty();
        pth.erase(
            std::remove_if(pth.begin(), pth.end(), [](const std::string &v)
                           { return v.empty(); }), // only keep non-zero sized path names
            pth.end());

        return ifAbs;
    }

    static std::string constructPath(std::vector<std::string> &pth)
    {
        std::string ret;
        for (auto &name : pth)
            ret.append(std::string("/") + name);
        return ret;
    }

    /**
     * @brief Get the Group Of File If Exist
     *
     * @param file_id
     * @param read
     * @param groupName
     * @return hid_t group_id, need releasing
     * @warning remember releasing returned group_id!
     */
    static hid_t GetGroupOfFileIfExist(hid_t file_id, bool read, const std::string &groupName, bool coll_on_meta)
    {
        hid_t group_id{-1};
        herr_t herr{0};

        auto pth = splitSString(groupName, '/');
        bool isAbs = processPath(pth);
        // std::cout << groupName << std::endl;
        DNDS_assert_info(isAbs, fmt::format("groupName: {}", groupName));
        if (pth.empty()) // is root itself
        {
            group_id = H5Gopen(file_id, "/", H5P_DEFAULT);
            DNDS_assert(group_id >= 0);
        }
        for (int i = 0; i < pth.size(); i++)
        {
            std::vector<std::string> pth_parent;
            for (int j = 0; j <= i; j++)
                pth_parent.push_back(pth[j]);
            auto parentGroupName = constructPath(pth_parent);
            hid_t lapl_id = H5Pcreate(H5P_LINK_ACCESS);
            DNDS_assert(lapl_id >= 0);
            if (coll_on_meta)
                herr = H5Pset_all_coll_metadata_ops(lapl_id, true), H5CHECK_Set;
            htri_t group_exists = H5Lexists(file_id, parentGroupName.c_str(), lapl_id);
            herr = H5Pclose(lapl_id), H5CHECK_Close;
            if (group_exists > 0)
            {
                // If the group exists, open it if it the deepest level
                if (i == pth.size() - 1)
                {
                    hid_t gapl_id = H5Pcreate(H5P_GROUP_ACCESS);
                    DNDS_assert(gapl_id >= 0);
                    if (coll_on_meta)
                        herr = H5Pset_all_coll_metadata_ops(gapl_id, true), H5CHECK_Set;
                    group_id = H5Gopen(file_id, parentGroupName.c_str(), gapl_id);
                    herr = H5Pclose(gapl_id), H5CHECK_Close;
                    // std::cout << parentGroupName << " exists" << std::endl;
                }
                else
                    group_id = -1;
            }
            else
            {
                DNDS_assert_info(!read, "file is read only, cannot create new group: " + groupName);

                // If the group does not exist, create it
                hid_t gapl_id = H5Pcreate(H5P_GROUP_ACCESS);
                DNDS_assert(gapl_id >= 0);
                if (coll_on_meta)
                    herr = H5Pset_all_coll_metadata_ops(gapl_id, true), H5CHECK_Set;
                group_id = H5Gcreate(file_id, parentGroupName.c_str(), H5P_DEFAULT, H5P_DEFAULT, gapl_id);
                DNDS_assert(group_id >= 0);
                herr = H5Pclose(gapl_id), H5CHECK_Close;
                // std::cout << parentGroupName << " created" << std::endl;
                if (i < pth.size() - 1)
                {
                    herr = H5Gclose(group_id), H5CHECK_Close;
                    group_id = -1;
                }
            }
        }

        return group_id;
    }

    void SerializerH5::OpenFile(const std::string &fName, bool read)
    {
        DNDS_check_throw_info(!hdf5Access.owns_lock() && h5file == H5I_INVALID_HID,
                              "close the previous HDF5 file before reopening its serializer");
        HDF5Access access(HDF5Mutex());
        if (!read && compression.Enabled())
            RowStartCheck(HDF5Compression::CanEncode(compression.filter),
                          "HDF5 encoder unavailable for filter " + std::to_string(compression.filter) + "; check HDF5_PLUGIN_PATH");
        hdf5Access = std::move(access);
        reading = read;
        cP = "";
        herr_t herr{0};
        hid_t plist_id = H5Pcreate(H5P_FILE_ACCESS);
        herr = H5Pset_fapl_mpio(plist_id, commDup, MPI_INFO_NULL), H5CHECK_Set; // Set up file access property list with parallel I/O access
        herr = H5Pset_all_coll_metadata_ops(plist_id, true), H5CHECK_Set;
        herr = H5Pset_coll_metadata_write(plist_id, true), H5CHECK_Set;
        if (read)
            h5file = H5Fopen(fName.c_str(), H5F_ACC_RDONLY, plist_id);
        else
            h5file = H5Fcreate(fName.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, plist_id);
        DNDS_assert_info(H5I_INVALID_HID != h5file, fmt::format(" attempted to {} file [{}]", read ? "read" : "write", fName));
        herr = H5Pclose(plist_id), H5CHECK_Close;
    }
    void SerializerH5::CloseFile()
    {
        CloseFileNonVirtual();
    }
    void SerializerH5::CloseFileNonVirtual()
    {
        cPathSplit.clear();
        dedupClear();
        cP.clear();

        if (H5I_INVALID_HID != h5file)
        {
            const auto status = H5Fclose(h5file);
            DNDS_assert_info(status >= 0, "HDF5 file close failed; output is not complete");
            h5file = H5I_INVALID_HID;
        }
        if (hdf5Access.owns_lock())
            hdf5Access.unlock();
    }
    void SerializerH5::CreatePath(const std::string &p)
    {
        herr_t herr{0};
        auto pth = splitSString(p, '/');
        bool isAbs = processPath(pth);
        std::vector<std::string> newPath = cPathSplit;
        if (isAbs)
            newPath = std::move(pth);
        else
            for (auto &name : pth)
                newPath.push_back(name);
        std::string nP = constructPath(newPath);
        hid_t group_id = GetGroupOfFileIfExist(h5file, reading, nP, collectiveMetadataRW);
        herr = H5Gclose(group_id), H5CHECK_Close;
    }
    void SerializerH5::GoToPath(const std::string &p)
    {
        auto pth = splitSString(p, '/');
        bool isAbs = processPath(pth);
        if (isAbs)
            cPathSplit = std::move(pth);
        else
            for (auto &name : pth)
                cPathSplit.push_back(name);
        cP = constructPath(cPathSplit);
        // DNDS_assert(jObj[nlohmann::json::json_pointer(cP)].is_object());
    }
    std::string SerializerH5::GetCurrentPath()
    {
        return cP;
    }

    // Structure to hold collected HDF5 information
    struct H5Contents
    {
        std::vector<std::string> groups;
        std::vector<std::string> datasets;
        std::vector<std::string> attributes;
    };

    struct TraverseData
    {
        // TraverseData is a short-lived per-call aggregate passed through the
        // HDF5 H5Literate callback; the reference is intentional so that the
        // callback mutates the caller's H5Contents directly.
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
        H5Contents &contents;
        std::string current_path;
        bool coll_on_meta;
        [[nodiscard]] std::string get_indent() const
        {
            // Brace-init `{n, ' '}` is ambiguous with std::string's
            // initializer_list<char> ctor and triggers -Wnarrowing; keep
            // the explicit std::string(n, ch) form.
            // NOLINTNEXTLINE(modernize-return-braced-init-list)
            return std::string(std::count(current_path.begin(), current_path.end(), '/') * 2, ' ');
        }
    };

    static herr_t link_iterate_cb(hid_t group_id, const char *name, const H5L_info_t *info, void *op_data)
    {
        herr_t herr = 0;
        auto *data = static_cast<TraverseData *>(op_data);
        bool coll_on_meta = data->coll_on_meta;
        std::string full_name = data->current_path + "/" + name;
        // We only care about hard links that represent HDF5 objects
        // std::cout << "name is " << name << std::endl;
        if (info->type == H5L_TYPE_HARD)
        {
            data->contents.groups.emplace_back(name);
            return 0;
        }
        else
        {
            // Handle soft links or external links if their names are also desired
            // std::cout << data->get_indent() << "Link: " << full_name << " (Non-hard link)" << std::endl;
        }
        return 0; // Continue iteration
    }

    // Callback for H5Aiterate (iterating attributes)
    static herr_t attribute_iterate_cb(hid_t obj_id, const char *attr_name, const H5A_info_t *info, void *op_data)
    {
        auto *data = static_cast<TraverseData *>(op_data);
        data->contents.attributes.emplace_back(attr_name);
        // std::string full_attr_name = data->current_path + "@" + attr_name; // Common convention for attribute paths
        // std::cout << data->get_indent() << "  Attribute: " << full_attr_name << std::endl; // Indent more for attributes
        return 0; // Continue iteration
    }

    std::set<std::string> SerializerH5::ListCurrentPath()
    {
        hid_t group_id = GetGroupOfFileIfExist(h5file, reading, cP, collectiveMetadataRW);
        H5Contents contents;
        TraverseData data{contents, cP, collectiveMetadataRW};
        herr_t herr{0};
        herr = H5Aiterate(group_id, H5_INDEX_NAME, H5_ITER_INC, nullptr, attribute_iterate_cb, &data), H5CHECK_Iter;
        herr = H5Literate(group_id, H5_INDEX_NAME, H5_ITER_INC, nullptr, link_iterate_cb, &data), H5CHECK_Iter;
        herr = H5Gclose(group_id), H5CHECK_Close; // don't forget this
        std::set<std::string> ret;
        for (auto &v : contents.attributes)
            ret.insert(v);
        for (auto &v : contents.groups)
            ret.insert(v);
        for (auto &v : contents.datasets)
            ret.insert(v);
        return ret;
    }

    template <typename T>
    // using T = int;
    void WriteAttributeScalar(const std::string &name, const T &v,
                              hid_t h5file, bool reading, const std::string &cP,
                              bool coll_on_meta)
    {
        hid_t T_H5TYPE = -1;
        if constexpr (std::is_same_v<T, int>)
            T_H5TYPE = H5T_NATIVE_INT;
        else if constexpr (std::is_same_v<T, index>)
            T_H5TYPE = DNDS_H5T_INDEX();
        else if constexpr (std::is_same_v<T, rowsize>)
            T_H5TYPE = DNDS_H5T_ROWSIZE();
        else if constexpr (std::is_same_v<T, real>)
            T_H5TYPE = DNDS_H5T_REAL();
        else if constexpr (std::is_same_v<T, std::string>)
            ; // pass
        else
            static_assert(std::is_same_v<T, real>);

        // `vV` is addressed via `&vV` in the non-string `if constexpr` branch
        // below; clang-tidy's check misses the template instantiation for
        // `T != std::string`.
        // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
        T vV = v;

        if constexpr (!std::is_same_v<T, std::string>)
        {
            herr_t herr{0};
            hid_t group_id = GetGroupOfFileIfExist(h5file, reading, cP, coll_on_meta);
            hid_t attr_space = H5Screate(H5S_SCALAR);
            hid_t aapl_id = H5Pcreate(H5P_ATTRIBUTE_ACCESS);
            if (coll_on_meta)
                herr = H5Pset_all_coll_metadata_ops(aapl_id, true), H5CHECK_Set;
            hid_t attr_id = H5Acreate(group_id, name.c_str(), T_H5TYPE, attr_space, H5P_DEFAULT, aapl_id);
            herr = H5Awrite(attr_id, T_H5TYPE, &vV), H5CHECK_Set;
            H5Aclose(attr_id);
            H5Pclose(aapl_id);
            H5Sclose(attr_space);
            H5Gclose(group_id);
        }
        else
        {
            hid_t group_id = GetGroupOfFileIfExist(h5file, reading, cP, coll_on_meta);

            herr_t herr{0};
            hid_t aapl_id = H5Pcreate(H5P_ATTRIBUTE_ACCESS);
            if (coll_on_meta)
                herr = H5Pset_all_coll_metadata_ops(aapl_id, true), H5CHECK_Set;
            hid_t scalar_space = H5Screate(H5S_SCALAR);
            hid_t string_type = H5Tcreate(H5T_STRING, std::max<size_t>(v.length(), 1));
            herr = H5Tset_strpad(string_type, H5T_STR_NULLPAD), H5CHECK_Set;
            hid_t type_attr_id = H5Acreate(group_id, name.c_str(), string_type, scalar_space, H5P_DEFAULT, aapl_id);
            DNDS_assert_info(type_attr_id >= 0, fmt::format("{}, {}, {}", name, v, cP));
            const char emptyString[1] = {'\0'};
            herr = H5Awrite(type_attr_id, string_type, v.empty() ? emptyString : v.data()), H5CHECK_Set;

            herr = H5Aclose(type_attr_id), H5CHECK_Close;
            herr = H5Tclose(string_type), H5CHECK_Close;
            herr = H5Pclose(aapl_id), H5CHECK_Close;
            herr = H5Sclose(scalar_space), H5CHECK_Close;
            herr = H5Gclose(group_id), H5CHECK_Close;
        }
    }

    void SerializerH5::WriteInt(const std::string &name, int v)
    {
        WriteAttributeScalar<int>(name, v, h5file, reading, cP, collectiveMetadataRW);
    }
    void SerializerH5::WriteIndex(const std::string &name, index v)
    {
        WriteAttributeScalar<index>(name, v, h5file, reading, cP, collectiveMetadataRW);
    }
    void SerializerH5::WriteReal(const std::string &name, real v)
    {
        WriteAttributeScalar<real>(name, v, h5file, reading, cP, collectiveMetadataRW);
    }

    static void H5_WriteDataset(hid_t loc, const char *name, index nGlobal, index nOffset, index nLocal,
                                hid_t file_dataType, hid_t mem_dataType, hid_t dxpl_id, hid_t dapl_id, int64_t chunksize, HDF5Compression compression,
                                const void *buf, int dim2 = -1)
    {
        int herr{0};
        DNDS_assert_info(nGlobal >= 0 && nLocal >= 0 && nOffset >= 0,
                         fmt::format("{},{},{}", nGlobal, nLocal, nOffset));
        int rank = dim2 >= 0 ? 2 : 1;
        std::array<hsize_t, 2> ranksFull{hsize_t(nGlobal), hsize_t(dim2)};
        std::array<hsize_t, 2> ranksFullUnlim{chunksize > 0 ? H5S_UNLIMITED : hsize_t(nGlobal), hsize_t(dim2)};
        std::array<hsize_t, 2> offset{hsize_t(nOffset), 0};
        std::array<hsize_t, 2> siz{hsize_t(nLocal), hsize_t(dim2)};
        hid_t memSpace = H5Screate_simple(rank, siz.data(), nullptr);
        hid_t fileSpace = H5Screate_simple(rank, ranksFull.data(), ranksFullUnlim.data());
        std::array<hsize_t, 2> chunk_dims{hsize_t(chunksize > 0 ? chunksize : 0), dim2 >= 0 ? hsize_t(dim2) : 0};
        hid_t dcpl_id = H5Pcreate(H5P_DATASET_CREATE);
        if (chunk_dims[0] > 0)
            herr = H5Pset_chunk(dcpl_id, dim2 > 0 ? 2 : 1, chunk_dims.data()), H5CHECK_Set;
        herr = compression.Apply(dcpl_id), H5CHECK_Set;

        hid_t dset_id = H5Dcreate(loc, name, file_dataType, fileSpace, H5P_DEFAULT, dcpl_id, dapl_id);
        DNDS_assert_info(H5I_INVALID_HID != dset_id, "dataset create failed");
        herr = H5Sclose(fileSpace);
        fileSpace = H5Dget_space(dset_id);
        herr |= H5Sselect_hyperslab(fileSpace, H5S_SELECT_SET, offset.data(), nullptr, siz.data(), nullptr);
        herr |= H5Dwrite(dset_id, mem_dataType, memSpace, fileSpace, dxpl_id, buf);
        herr |= H5Dclose(dset_id);
        herr |= H5Pclose(dcpl_id);
        herr |= H5Sclose(fileSpace);
        herr |= H5Sclose(memSpace);
        DNDS_assert_info(herr >= 0,
                         "h5 error " + fmt::format(
                                           "nGlobal {}, nOffset {}, nLocal {}, name {}",
                                           nGlobal, nOffset, nLocal, name));
    } //! currently a direct copy

    template <typename T = index>
    // using T = index;
    static void WriteDataVector(const std::string &name, const T *v, size_t size, ArrayGlobalOffset offset, int64_t chunksize, HDF5Compression compression,
                                hid_t h5file, bool reading, const std::string &cP, const MPIInfo &mpi, MPI_Comm commDup,
                                bool coll_on_meta, bool coll_on_data)
    {
        hid_t T_H5TYPE = H5T_NATIVE_INT;
        if constexpr (std::is_same_v<T, index>)
            T_H5TYPE = DNDS_H5T_INDEX();
        else if constexpr (std::is_same_v<T, rowsize>)
            T_H5TYPE = DNDS_H5T_ROWSIZE();
        else if constexpr (std::is_same_v<T, real>)
            T_H5TYPE = DNDS_H5T_REAL();
        else if constexpr (std::is_same_v<T, uint8_t>)
            T_H5TYPE = H5T_NATIVE_UINT8;
        else
            static_assert(std::is_same_v<T, uint8_t>);

        herr_t herr{0};
        hid_t dxpl_id = H5Pcreate(H5P_DATASET_XFER);
        // Parallel filtered writes require collective transfers, including
        // global-unique vectors for which only one rank has payload.
        if (((offset.isDist() || offset == ArrayGlobalOffset_Parts) && coll_on_data) || compression.Enabled())
            herr = H5Pset_dxpl_mpio(dxpl_id, H5FD_MPIO_COLLECTIVE), H5CHECK_Set;
        else
            herr = H5Pset_dxpl_mpio(dxpl_id, H5FD_MPIO_INDEPENDENT), H5CHECK_Set;
        DNDS_assert_info(herr >= 0, "h5 error");
        // if is dist array, we use coll metadata
        hid_t dapl_id = H5Pcreate(H5P_DATASET_ACCESS);
        if (coll_on_meta)
            herr = H5Pset_all_coll_metadata_ops(dapl_id, true), H5CHECK_Set;

        hid_t group_id = GetGroupOfFileIfExist(h5file, reading, cP, coll_on_meta);
        if (offset == ArrayGlobalOffset_One)
        {
            uint64_t nGlobalU = mpi.rank == 0 ? uint64_t(size) : 0;
            MPI::Bcast(&nGlobalU, 1, MPI_UINT64_T, 0, commDup);
            H5_WriteDataset(group_id, name.c_str(), index(nGlobalU), 0, mpi.rank == 0 ? index(size) : 0,
                            T_H5TYPE, T_H5TYPE, dxpl_id, dapl_id, chunksize, compression,
                            v);
        }
        else if (offset == ArrayGlobalOffset_Parts) // now we force it to be
        {
            uint64_t sizeU{size}, sizeOff{0}, sizeGlobal{0};
            MPI::Scan(&sizeU, &sizeOff, 1, MPI_UINT64_T, MPI_SUM, commDup);
            sizeGlobal = sizeOff;
            MPI::Bcast(&sizeGlobal, 1, MPI_UINT64_T, mpi.size - 1, commDup);
            sizeOff -= sizeU;

            H5_WriteDataset(group_id, name.c_str(), sizeGlobal, sizeOff, size,
                            T_H5TYPE, T_H5TYPE, dxpl_id, dapl_id, chunksize, compression,
                            v);
            // rank offset array
            std::array<index, 2> offsetC = {index(sizeOff), index(sizeGlobal)};
            H5_WriteDataset(group_id, (name + "::rank_offsets").c_str(), mpi.size + 1, mpi.rank, (mpi.rank == mpi.size - 1) ? 2 : 1,
                            DNDS_H5T_INDEX(), DNDS_H5T_INDEX(), dxpl_id, dapl_id, chunksize, compression,
                            offsetC.data());
        }
        else if (offset.isDist())
        {

            H5_WriteDataset(group_id, name.c_str(), offset.size(), offset.offset(), size,
                            T_H5TYPE, T_H5TYPE, dxpl_id, dapl_id, chunksize, compression,
                            v);
            // rank offset array
            std::array<index, 2> offsetC = {offset.offset(), offset.size()};
            H5_WriteDataset(group_id, (name + "::rank_offsets").c_str(), mpi.size + 1, mpi.rank, (mpi.rank == mpi.size - 1) ? 2 : 1,
                            DNDS_H5T_INDEX(), DNDS_H5T_INDEX(), dxpl_id, dapl_id, chunksize, compression,
                            offsetC.data());
        }
        else
            DNDS_assert_info(false, "offset ill-formed");

        herr = H5Pclose(dxpl_id), H5CHECK_Close;
        herr = H5Pclose(dapl_id), H5CHECK_Close;
        herr = H5Gclose(group_id), H5CHECK_Close;
    }

    void SerializerH5::WriteIndexVector(const std::string &name, const std::vector<index> &v, ArrayGlobalOffset offset)
    {
        WriteDataVector<index>(name, v.data(), v.size(), offset, chunksize, compression, h5file, reading, cP, mpi, commDup, collectiveMetadataRW, collectiveDataRW);
    }
    void SerializerH5::WriteRowsizeVector(const std::string &name, const std::vector<rowsize> &v, ArrayGlobalOffset offset)
    {
        WriteDataVector<rowsize>(name, v.data(), v.size(), offset, chunksize, compression, h5file, reading, cP, mpi, commDup, collectiveMetadataRW, collectiveDataRW);
    }
    void SerializerH5::WriteRealVector(const std::string &name, const std::vector<real> &v, ArrayGlobalOffset offset)
    {
        WriteDataVector<real>(name, v.data(), v.size(), offset, chunksize, compression, h5file, reading, cP, mpi, commDup, collectiveMetadataRW, collectiveDataRW);
    }
    void SerializerH5::WriteString(const std::string &name, const std::string &v)
    {
        WriteAttributeScalar<std::string>(name, v, h5file, reading, cP, collectiveMetadataRW);
    }
    void SerializerH5::WriteSharedIndexVector(const std::string &name, const ssp<host_device_vector<index>> &v, ArrayGlobalOffset offset)
    {
        std::string refPath;
        index CanNotShare = dedupLookup(v, refPath) ? 0 : 1;
        MPI::AllreduceOneIndex(CanNotShare, MPI_MAX, MPIInfo{commDup, mpi.rank, mpi.size});
        if (!CanNotShare)
            this->WriteString(name + "::ref", refPath);
        else
        {
            WriteDataVector<index>(name, v->data(), v->size(), offset, chunksize, compression, h5file, reading, cP, mpi, commDup, collectiveMetadataRW, collectiveDataRW);
            dedupRegister(v, cP + "/" + name);
        }
    }
    void SerializerH5::WriteSharedRowsizeVector(const std::string &name, const ssp<host_device_vector<rowsize>> &v, ArrayGlobalOffset offset)
    {
        std::string refPath;
        index CanNotShare = dedupLookup(v, refPath) ? 0 : 1;
        MPI::AllreduceOneIndex(CanNotShare, MPI_MAX, MPIInfo{commDup, mpi.rank, mpi.size});
        if (!CanNotShare)
            this->WriteString(name + "::ref", refPath);
        else
        {
            WriteDataVector<rowsize>(name, v->data(), v->size(), offset, chunksize, compression, h5file, reading, cP, mpi, commDup, collectiveMetadataRW, collectiveDataRW);
            dedupRegister(v, cP + "/" + name);
        }
    }

    template <typename T>
    // using T = int;
    void ReadAttributeScalar(const std::string &name, T &v,
                             hid_t h5file, bool reading, const std::string &cP,
                             bool coll_on_meta)
    {
        hid_t T_H5TYPE = -1;
        if constexpr (std::is_same_v<T, int>)
            T_H5TYPE = H5T_NATIVE_INT;
        else if constexpr (std::is_same_v<T, index>)
            T_H5TYPE = DNDS_H5T_INDEX();
        else if constexpr (std::is_same_v<T, rowsize>)
            T_H5TYPE = DNDS_H5T_ROWSIZE();
        else if constexpr (std::is_same_v<T, real>)
            T_H5TYPE = DNDS_H5T_REAL();
        else if constexpr (std::is_same_v<T, std::string>)
            ; // pass
        else
            static_assert(std::is_same_v<T, real>);

        if constexpr (!std::is_same_v<T, std::string>)
        {
            herr_t herr{0};
            hid_t group_id = GetGroupOfFileIfExist(h5file, reading, cP, coll_on_meta);
            hid_t aapl_id = H5Pcreate(H5P_ATTRIBUTE_ACCESS);
            if (coll_on_meta)
                herr = H5Pset_all_coll_metadata_ops(aapl_id, true), H5CHECK_Set;
            // herr = H5Pset_coll_metadata_write(aapl_id, true), H5CHECK_Set;  // setting to present in dapl
            hid_t attr_id = H5Aopen(group_id, name.c_str(), aapl_id);
            DNDS_assert_info(attr_id >= 0, fmt::format("attempting to open attribute [{}/{}] failed", cP, name));
            hid_t attr_space = H5Aget_space(attr_id);
            int ndims = H5Sget_simple_extent_ndims(attr_space);
            DNDS_assert_info(ndims == 0, fmt::format("attempting to read attribute [{}/{}] which is not scalar", cP, name));
            herr = H5Aread(attr_id, T_H5TYPE, &v), H5CHECK_Set;
            herr = H5Aclose(attr_id), H5CHECK_Close;
            herr = H5Pclose(aapl_id), H5CHECK_Close;
            herr = H5Sclose(attr_space), H5CHECK_Close;
            herr = H5Gclose(group_id), H5CHECK_Close;
        }
        else
        {
            herr_t herr{0};
            hid_t group_id = GetGroupOfFileIfExist(h5file, reading, cP, coll_on_meta);
            hid_t aapl_id = H5Pcreate(H5P_ATTRIBUTE_ACCESS);
            if (coll_on_meta)
            {
                herr = H5Pset_all_coll_metadata_ops(aapl_id, true), H5CHECK_Set;
                // herr = H5Pset_coll_metadata_write(aapl_id, true), H5CHECK_Set; // setting not present in aapl
            }
            hid_t attr_id = H5Aopen(group_id, name.c_str(), aapl_id);
            DNDS_assert_info(attr_id >= 0, fmt::format("attempting to open attribute [{}/{}] failed", cP, name));
            hid_t attr_space = H5Aget_space(attr_id);
            int ndims = H5Sget_simple_extent_ndims(attr_space);
            DNDS_assert_info(ndims == 0, fmt::format("attempting to read attribute [{}/{}] which is not scalar", cP, name));
            hid_t dtype_id = H5Aget_type(attr_id);
            bool is_varlen = H5Tis_variable_str(dtype_id);

            if (is_varlen)
            {
                // Variable-length string: HDF5 will allocate memory
                char *attr_value = nullptr;
                // H5Aread wants `void *buf`; the multi-level-implicit-pointer
                // check requires an explicit reinterpret to silence the
                // `char ** -> void *` conversion inside the argument parens.
                // NOLINTNEXTLINE(bugprone-multi-level-implicit-pointer-conversion)
                herr = H5Aread(attr_id, dtype_id, &attr_value), H5CHECK_Set;
                // std::cout << "Read Attribute (Variable-Length): " << attr_value << "\n";
                v = attr_value;            // copy as null-terminated string
                H5free_memory(attr_value); // Must free memory manually
            }
            else
            {
                // Fixed-length string: Allocate buffer based on datatype size
                size_t size = H5Tget_size(dtype_id);
                std::vector<char> buffer(size + 1, '\0'); // +1 for null terminator
                herr = H5Aread(attr_id, dtype_id, buffer.data()), H5CHECK_Set;
                // std::cout << "Read Attribute (Fixed-Length): " << buffer.data() << "\n";
                v = buffer.data(); // copy as null-terminated string
            }

            herr = H5Tclose(dtype_id), H5CHECK_Close;
            herr = H5Aclose(attr_id), H5CHECK_Close;
            herr = H5Pclose(aapl_id), H5CHECK_Close;
            herr = H5Sclose(attr_space), H5CHECK_Close;
            herr = H5Gclose(group_id), H5CHECK_Close;
        }
    }

    void SerializerH5::ReadInt(const std::string &name, int &v)
    {
        ReadAttributeScalar<int>(name, v, h5file, reading, cP, collectiveMetadataRW);
    }
    void SerializerH5::ReadIndex(const std::string &name, index &v)
    {
        ReadAttributeScalar<index>(name, v, h5file, reading, cP, collectiveMetadataRW);
    }
    void SerializerH5::ReadReal(const std::string &name, real &v)
    {
        ReadAttributeScalar<real>(name, v, h5file, reading, cP, collectiveMetadataRW);
    }

    /**
     * @brief
     *
     * when #buf == 2, only set nGlobal and dim2
     *
     * @param loc
     * @param name
     * @param nGlobal
     * @param nOffset
     * @param nLocal
     * @param file_dataType
     * @param mem_dataType
     * @param plist_id
     * @param dcpl_id
     * @param dapl_id
     * @param buf
     * @param dim2
     */
    // When dxpl_id uses collective I/O (H5FD_MPIO_COLLECTIVE), every rank MUST
    // call H5Dread even if nLocal==0.  Callers must provide a valid (possibly
    // dummy) buf pointer; do NOT skip this function based on nLocal==0.
    static void H5_ReadDataset(hid_t loc, const char *name, index &nGlobal, index nOffset, index nLocal,
                               hid_t mem_dataType, hid_t dxpl_id, hid_t dapl_id,
                               void *buf, int &dim2)
    {
        int herr{0};
        hid_t dset_id = H5Dopen(loc, name, dapl_id);
        DNDS_assert_info(dset_id >= 0, fmt::format("dataset [{}] open failed", name));
        hid_t fileSpace = H5Dget_space(dset_id);
        DNDS_assert_info(fileSpace >= 0, fmt::format("dataset [{}] filespace open failed", name));
        int ndims = H5Sget_simple_extent_ndims(fileSpace);
        DNDS_assert_info(ndims == 1 || ndims == 2, fmt::format("dataset [{}] not having 1 or 2 dims!", name));
        std::array<hsize_t, 2> sizes{};
        ndims = H5Sget_simple_extent_dims(fileSpace, sizes.data(), nullptr);
        if (ndims == 2)
            dim2 = sizes[1];
        else
            dim2 = -1;
        nGlobal = sizes[0];

        if (buf != nullptr)
        {
            int rank = dim2 >= 0 ? 2 : 1;
            std::array<hsize_t, 2> offset{hsize_t(nOffset), 0};
            std::array<hsize_t, 2> siz{hsize_t(nLocal), hsize_t(dim2)};
            hid_t memSpace = H5Screate_simple(rank, siz.data(), nullptr);
            DNDS_assert(memSpace > 0);
            herr = H5Sselect_hyperslab(fileSpace, H5S_SELECT_SET, offset.data(), nullptr, siz.data(), nullptr), H5CHECK_Set;
            herr = H5Dread(dset_id, mem_dataType, memSpace, fileSpace, dxpl_id, buf), H5CHECK_Set;
            herr = H5Sclose(memSpace), H5CHECK_Close;
        }
        herr = H5Dclose(dset_id), H5CHECK_Close;
        herr = H5Sclose(fileSpace), H5CHECK_Close;
    }

    template <typename T = index>
    // using T = index;
    static void ReadDataVector(const std::string &name, T *v, size_t &size, ArrayGlobalOffset &offset,
                               hid_t h5file, bool reading, const std::string &cP, const MPIInfo &mpi,
                               bool coll_on_meta, bool coll_on_data)
    {
        hid_t T_H5TYPE = H5T_NATIVE_INT;
        if constexpr (std::is_same_v<T, index>)
            T_H5TYPE = DNDS_H5T_INDEX();
        else if constexpr (std::is_same_v<T, rowsize>)
            T_H5TYPE = DNDS_H5T_ROWSIZE();
        else if constexpr (std::is_same_v<T, real>)
            T_H5TYPE = DNDS_H5T_REAL();
        else if constexpr (std::is_same_v<T, uint8_t>)
            T_H5TYPE = H5T_NATIVE_UINT8;
        else
            static_assert(std::is_same_v<T, uint8_t>);

        herr_t herr{0};
        hid_t dxpl_id = H5Pcreate(H5P_DATASET_XFER);
        if ((offset.isDist() || offset == ArrayGlobalOffset_One) && coll_on_data) //! is this necessary?
            herr = H5Pset_dxpl_mpio(dxpl_id, H5FD_MPIO_COLLECTIVE), H5CHECK_Set;
        else
            herr = H5Pset_dxpl_mpio(dxpl_id, H5FD_MPIO_INDEPENDENT), H5CHECK_Set;

        // if is dist array, we use coll metadata
        hid_t dapl_id = H5Pcreate(H5P_DATASET_ACCESS);
        if (coll_on_meta)
        {
            herr = H5Pset_all_coll_metadata_ops(dapl_id, offset.isDist() || offset == ArrayGlobalOffset_One), H5CHECK_Set;
            // herr = H5Pset_coll_metadata_write(dapl_id, offset.isDist() || offset == ArrayGlobalOffset_One), H5CHECK_Set;  // tsetting to present in dapl
        }
        hid_t group_id = GetGroupOfFileIfExist(h5file, reading, cP, coll_on_meta);

        if (offset == ArrayGlobalOffset_Unknown) // need detection, auto ArrayGlobalOffset_Parts or distributed array
        {
            DNDS_assert(v == nullptr); // must be a size-query call

            hid_t lapl_id = H5Pcreate(H5P_LINK_ACCESS);
            DNDS_assert(lapl_id >= 0);
            if (coll_on_meta)
                herr = H5Pset_all_coll_metadata_ops(lapl_id, offset.isDist() || offset == ArrayGlobalOffset_One), H5CHECK_Set;
            htri_t exists_single = H5Lexists(group_id, name.c_str(), lapl_id);
            htri_t exists_rank_offsets = H5Lexists(group_id, (name + "::rank_offsets").c_str(), lapl_id);
            herr = H5Pclose(lapl_id), H5CHECK_Close;

            if (exists_single > 0)
            {
                if (exists_rank_offsets > 0)
                {
                    index nGlobal_offsets{-1};
                    int dim2_offsets{-1};
                    H5_ReadDataset(group_id, (name + "::rank_offsets").c_str(), nGlobal_offsets, -1, -1, DNDS_H5T_INDEX(), dxpl_id, dapl_id, nullptr, dim2_offsets);
                    DNDS_assert(dim2_offsets == -1);
                    if (nGlobal_offsets == mpi.size + 1)
                    {
                        std::array<index, 2> offsets = {-1, -1};
                        H5_ReadDataset(group_id, (name + "::rank_offsets").c_str(), nGlobal_offsets, mpi.rank, 2, DNDS_H5T_INDEX(), dxpl_id, dapl_id, offsets.data(), dim2_offsets);
                        index nGlobal{-1};
                        int dim2{-1};
                        H5_ReadDataset(group_id, name.c_str(), nGlobal, -1, -1, T_H5TYPE, dxpl_id, dapl_id, nullptr, dim2);
                        DNDS_assert(dim2 == -1);
                        DNDS_assert(offsets[1] >= offsets[0]);
                        offset = ArrayGlobalOffset{nGlobal, offsets[0]};
                        size = offsets[1] - offsets[0];
                    }
                    else
                    {
                        DNDS_assert_info(false, "no valid determination" +
                                                    fmt::format(" [{} {}], ", exists_single, exists_rank_offsets) + name);
                    }
                }
                else
                {
                    DNDS_assert_info(false, "no valid determination; arrays of ArrayGlobalOffset_One need to be explicitly designated" +
                                                fmt::format(" [{} {}], ", exists_single, exists_rank_offsets) + name);
                }
            }
            else
                DNDS_assert_info(false, "no valid determination; no dataset found " +
                                            fmt::format(" [{} {}], ", exists_single, exists_rank_offsets) + name);
        }
        else
        {
            if (offset == ArrayGlobalOffset_One)
            {
                index nGlobal{-1};
                int dim2{-1};
                if (v != nullptr)
                {
                    H5_ReadDataset(group_id, name.c_str(), nGlobal, 0, size, T_H5TYPE, dxpl_id, dapl_id, v, dim2);
                    DNDS_assert(dim2 == -1);
                    DNDS_assert(size == nGlobal);
                }
                else
                {
                    H5_ReadDataset(group_id, name.c_str(), nGlobal, -1, -1, T_H5TYPE, dxpl_id, dapl_id, nullptr, dim2);
                    DNDS_assert(dim2 == -1);
                    size = nGlobal;
                }
            }
            // else if (offset == ArrayGlobalOffset_Parts)
            // {
            //     index nGlobal{-1};
            //     int dim2{-1};
            //     if (v != nullptr)
            //     {
            //         H5_ReadDataset(group_id, (name + "::" + std::to_string(mpi.rank)).c_str(), nGlobal, 0, size, T_H5TYPE, dxpl_id, dapl_id, v, dim2);
            //         DNDS_assert(dim2 == -1);
            //         DNDS_assert_info(size == nGlobal, fmt::format(", {}, {}", size, nGlobal));
            //     }
            //     else
            //     {
            //         H5_ReadDataset(group_id, (name + "::" + std::to_string(mpi.rank)).c_str(), nGlobal, -1, -1, T_H5TYPE, dxpl_id, dapl_id, nullptr, dim2);
            //         DNDS_assert(dim2 == -1);
            //         size = nGlobal;
            //     }
            // }
            else if (offset == ArrayGlobalOffset_EvenSplit)
            {
                // Even-split read: first pass (v==nullptr) queries global size,
                // computes local range, and resolves offset to a distributed slice.
                index nGlobal{-1};
                int dim2{-1};
                DNDS_assert_info(v == nullptr, "EvenSplit second pass must use the resolved distributed offset");
                H5_ReadDataset(group_id, name.c_str(), nGlobal, -1, -1, T_H5TYPE, dxpl_id, dapl_id, nullptr, dim2);
                DNDS_assert(dim2 == -1);
                auto [start, end] = EvenSplitRange(mpi.rank, mpi.size, nGlobal);
                size = end - start;
                offset = ArrayGlobalOffset{index(size), start};
            }
            else if (offset.isDist())
            {
                if (v == nullptr)
                {
                    // First pass (size query): local size is already in offset.size().
                    size = offset.size();
                }
                else
                {
                    // Second pass (data read): read `size` elements at offset.offset().
                    // size==0 is valid for ranks with empty partitions (nGlobal < nRanks).
                    index nGlobal{-1};
                    int dim2{-1};
                    H5_ReadDataset(group_id, name.c_str(), nGlobal, offset.offset(), size, T_H5TYPE, dxpl_id, dapl_id, v, dim2);
                    DNDS_assert(dim2 == -1);
                }
            }
            else
                DNDS_assert_info(false, "offset ill-formed");
        }

        herr = H5Pclose(dxpl_id), H5CHECK_Close;
        herr = H5Pclose(dapl_id), H5CHECK_Close;
        herr = H5Gclose(group_id), H5CHECK_Close;
    }

    index SerializerH5::IndexVectorSize(const std::string &name)
    {
        size_t size = 0;
        auto offset = ArrayGlobalOffset_One;
        ReadDataVector<index>(name, nullptr, size, offset, h5file, reading, cP, mpi, collectiveMetadataRW, collectiveDataRW);
        RowStartCheck(size <= size_t(INT64_MAX), "index metadata extent exceeds native Array range");
        return index(size);
    }

    void SerializerH5::ReadIndexVector(const std::string &name, std::vector<index> &v, ArrayGlobalOffset &offset)
    {
        size_t size{0};
        index dummy{};
        ReadDataVector<index>(name, nullptr, size, offset, h5file, reading, cP, mpi, collectiveMetadataRW, collectiveDataRW);
        v.resize(size);
        DNDS_assert(!(offset == ArrayGlobalOffset_Unknown));
        ReadDataVector<index>(name, size == 0 ? &dummy : v.data(), size, offset, h5file, reading, cP, mpi, collectiveMetadataRW, collectiveDataRW);
    }
    void SerializerH5::ReadRowsizeVector(const std::string &name, std::vector<rowsize> &v, ArrayGlobalOffset &offset)
    {
        size_t size{0};
        rowsize dummy{};
        ReadDataVector<rowsize>(name, nullptr, size, offset, h5file, reading, cP, mpi, collectiveMetadataRW, collectiveDataRW);
        v.resize(size);
        DNDS_assert(!(offset == ArrayGlobalOffset_Unknown));
        ReadDataVector<rowsize>(name, size == 0 ? &dummy : v.data(), size, offset, h5file, reading, cP, mpi, collectiveMetadataRW, collectiveDataRW);
    }
    void SerializerH5::ReadRealVector(const std::string &name, std::vector<real> &v, ArrayGlobalOffset &offset)
    {
        size_t size{0};
        real dummy{};
        ReadDataVector<real>(name, nullptr, size, offset, h5file, reading, cP, mpi, collectiveMetadataRW, collectiveDataRW);
        v.resize(size);
        DNDS_assert(!(offset == ArrayGlobalOffset_Unknown));
        ReadDataVector<real>(name, size == 0 ? &dummy : v.data(), size, offset, h5file, reading, cP, mpi, collectiveMetadataRW, collectiveDataRW);
    }
    void SerializerH5::ReadString(const std::string &name, std::string &v)
    {
        ReadAttributeScalar<std::string>(name, v, h5file, reading, cP, collectiveMetadataRW);
    }
    std::string SerializerH5::ResolveSharedIndexPath(const std::string &name)
    {
        herr_t herr = 0;
        std::string refPath;
        hid_t group_id = GetGroupOfFileIfExist(h5file, reading, cP, collectiveMetadataRW);
        htri_t exists_ref = H5Aexists(group_id, (name + "::ref").c_str());
        herr = H5Gclose(group_id), H5CHECK_Close;
        if (exists_ref > 0)
        {
            this->ReadString(name + "::ref", refPath);
        }
        else
        {
            refPath = cP + "/" + name;
        }
        return refPath;
    }

    void SerializerH5::ReadSharedIndexVector(const std::string &name, ssp<host_device_vector<index>> &v, ArrayGlobalOffset &offset)
    {
        using tValue = host_device_vector<index>;
        auto refPath = ResolveSharedIndexPath(name);

        size_t size = 0;
        ReadDataVector<index>(refPath, nullptr, size, offset, h5file, reading, "/", mpi, collectiveMetadataRW, collectiveDataRW);
        DNDS_assert(!(offset == ArrayGlobalOffset_Unknown));
        if (offset.isDist())
            offset = ArrayGlobalOffset{index(size), offset.offset()};
        ssp<tValue> result;
        int cached = sharedReadLookup(refPath, offset, result), allCached = 0;
        MPI::Allreduce(&cached, &allCached, 1, MPI_INT, MPI_MIN, commDup);
        if (!allCached)
        {
            result = std::make_shared<tValue>(size);
            index dummy{};
            ReadDataVector<index>(refPath, size == 0 ? &dummy : result->data(), size, offset, h5file, reading, "/", mpi, collectiveMetadataRW, collectiveDataRW);
            sharedReadRegister(refPath, offset, result);
        }
        v = std::move(result);
    }
    void SerializerH5::ReadSharedRowsizeVector(const std::string &name, ssp<host_device_vector<rowsize>> &v, ArrayGlobalOffset &offset)
    {
        using tValue = host_device_vector<rowsize>;
        herr_t herr = 0;
        std::string refPath;
        hid_t group_id = GetGroupOfFileIfExist(h5file, reading, cP, collectiveMetadataRW);
        htri_t exists_ref = H5Aexists(group_id, (name + "::ref").c_str());
        herr = H5Gclose(group_id), H5CHECK_Close;
        if (exists_ref > 0)
        {
            this->ReadString(name + "::ref", refPath);
        }
        else
        {
            refPath = cP + "/" + name;
        }

        size_t size = 0;
        ReadDataVector<rowsize>(refPath, nullptr, size, offset, h5file, reading, "/", mpi, collectiveMetadataRW, collectiveDataRW);
        DNDS_assert(!(offset == ArrayGlobalOffset_Unknown));
        if (offset.isDist())
            offset = ArrayGlobalOffset{index(size), offset.offset()};
        ssp<tValue> result;
        int cached = sharedReadLookup(refPath, offset, result), allCached = 0;
        MPI::Allreduce(&cached, &allCached, 1, MPI_INT, MPI_MIN, commDup);
        if (!allCached)
        {
            result = std::make_shared<tValue>(size);
            rowsize dummy{};
            ReadDataVector<rowsize>(refPath, size == 0 ? &dummy : result->data(), size, offset, h5file, reading, "/", mpi, collectiveMetadataRW, collectiveDataRW);
            sharedReadRegister(refPath, offset, result);
        }
        v = std::move(result);
    }
    void SerializerH5::WriteSharedRowStartVector(const std::string &name,
                                                 const ssp<const host_device_vector<index>> &v, ArrayGlobalOffset data)
    {
        ValidateRowStartWrite(v, data);
        auto found = rowStartWrites.find(v.get());
        bool allCached = RowStartAll(found != rowStartWrites.end());
        if (allCached && RowStartSamePath(found->second.path))
        {
            WriteString(name + "::ref", found->second.path);
            return;
        }
        // Only this first encoding needs a temporary; dedup tracks the original
        // local vector. Do not shift the live array or publish this in raw caches.
        size_t count = v->size() - (mpi.rank == mpi.size - 1 ? 0 : 1);
        host_device_vector<index> global(count);
        for (size_t i = 0; i < count; ++i)
            global[i] = (*v)[i] + data.offset();
        index dummy{};
        WriteDataVector<index>(name, count ? global.data() : &dummy, count, ArrayGlobalOffset_Parts,
                               chunksize, compression, h5file, reading, cP, mpi, commDup, collectiveMetadataRW, collectiveDataRW);
        rowStartWrites.insert_or_assign(v.get(), RowStartWriteEntry{v, data, v->size(), cP + "/" + name});
    }

    ArrayGlobalOffset SerializerH5::ReadSharedRowStartVector(const std::string &name,
                                                             ssp<host_device_vector<index>> &v, ArrayGlobalOffset rows)
    {
        auto path = ResolveSharedIndexPath(name);
        ValidateRowStartRead(path, rows);
        auto found = rowStartReads.find(path);
        if (!RowStartAll(found != rowStartReads.end()))
        {
            size_t size = size_t(rows.size()) + 1;
            auto raw = std::make_shared<host_device_vector<index>>(size);
            auto region = ArrayGlobalOffset{index(size), rows.offset()};
            ReadDataVector<index>(path, raw->data(), size, region, h5file, reading, "/", mpi, collectiveMetadataRW, collectiveDataRW);
            auto data = NormalizeRowStarts(*raw, true);
            // A rank with a hit still participates in I/O but retains its already
            // published allocation when another rank needs to populate its cache.
            if (found == rowStartReads.end())
                found = rowStartReads.emplace(path, RowStartReadEntry{rows, data, std::move(raw)}).first;
        }
        v = found->second.local;
        return found->second.data;
    }

    namespace
    {
        struct ByteH5Handle
        {
            hid_t value;
            herr_t (*close)(hid_t);
            ~ByteH5Handle()
            {
                if (value >= 0)
                    close(value);
            }
        };

        // File bytes are contiguous; the HDF5 memory selection visits only the
        // logical intervals in increasing address order, omitting row padding.
        // Even empty ranks enter exactly one dataset payload operation.
        void TransferByteSegments(hid_t dataset, bool read, const void *data, index memoryBytes,
                                  const std::vector<ByteMemorySegment> &segments,
                                  index fileOffset, index count, hid_t transfer, const ByteFilePattern *pattern = nullptr)
        {
            ByteH5Handle fileSpace{H5Dget_space(dataset), H5Sclose};
            const hsize_t memoryExtent = hsize_t(std::max<index>(memoryBytes, 1));
            ByteH5Handle memorySpace{H5Screate_simple(1, &memoryExtent, nullptr), H5Sclose};
            DNDS_assert_info(fileSpace.value >= 0 && memorySpace.value >= 0, "byte segment spaces could not be opened");
            herr_t status = H5Sselect_none(memorySpace.value);
            status |= H5Sselect_none(fileSpace.value);
            for (const auto &segment : segments)
                if (segment.size)
                {
                    const hsize_t start = hsize_t(segment.offset), length = hsize_t(segment.size);
                    status |= H5Sselect_hyperslab(memorySpace.value, H5S_SELECT_OR, &start, nullptr, &length, nullptr);
                }
            if (count)
            {
                const hsize_t start = hsize_t(fileOffset), length = hsize_t(count);
                if (pattern)
                {
                    const hsize_t stride = hsize_t(pattern->strideBytes), repeats = hsize_t(pattern->count), block = hsize_t(pattern->blockBytes);
                    status |= H5Sselect_hyperslab(fileSpace.value, H5S_SELECT_SET, &start, &stride, &repeats, &block);
                }
                else
                    status |= H5Sselect_hyperslab(fileSpace.value, H5S_SELECT_SET, &start, nullptr, &length, nullptr);
            }
            DNDS_assert_info(status >= 0, "byte segment selection failed");
            uint8_t dummy = 0;
            const void *buffer = count ? data : &dummy;
            if (read)
                status = H5Dread(dataset, H5T_NATIVE_UINT8, memorySpace.value, fileSpace.value, transfer, const_cast<void *>(buffer));
            else
                status = H5Dwrite(dataset, H5T_NATIVE_UINT8, memorySpace.value, fileSpace.value, transfer, buffer);
            DNDS_assert_info(status >= 0, "direct byte segment payload transfer failed");
        }
    }

    void SerializerH5::WriteByteSegments(const std::string &name, const uint8_t *data, index memoryBytes,
                                         const std::vector<ByteMemorySegment> &segments, ArrayGlobalOffset offset)
    {
        const index local = ValidateByteSegments(data, memoryBytes, segments);
        RowStartCheck(!reading && (offset == ArrayGlobalOffset_Parts || offset == ArrayGlobalOffset_One || offset.isDist()),
                      "Invalid direct byte segment write mode");
        RowStartCheck(RowStartSamePath(cP + "/" + name + ":" + std::to_string(offset.isDist() ? 0 : offset.offset())),
                      "Direct byte segment write schedule differs between ranks");
        std::vector<index> counts(size_t(mpi.size), 0);
        MPI_Allgather(&local, 1, DNDS_MPI_INDEX, counts.data(), 1, DNDS_MPI_INDEX, commDup);
        index global = 0, start = 0, count = local;
        bool valid = true;
        for (int rank = 0; rank < mpi.size; ++rank)
        {
            valid = valid && counts[size_t(rank)] <= std::numeric_limits<index>::max() - global;
            if (valid)
            {
                if (rank < mpi.rank)
                    start += counts[size_t(rank)];
                global += counts[size_t(rank)];
            }
        }
        if (offset == ArrayGlobalOffset_One)
        {
            global = counts.front();
            start = 0;
            count = mpi.rank == 0 ? local : 0;
        }
        else if (offset.isDist())
            valid = valid && offset.size() == global && offset.offset() == start;
        RowStartCheck(valid, "Direct byte segment global extent overflows or explicit partition is not rank-contiguous");
        ByteH5Handle group{GetGroupOfFileIfExist(h5file, reading, cP, collectiveMetadataRW), H5Gclose};
        ByteH5Handle transfer{H5Pcreate(H5P_DATASET_XFER), H5Pclose};
        ByteH5Handle access{H5Pcreate(H5P_DATASET_ACCESS), H5Pclose};
        ByteH5Handle creation{H5Pcreate(H5P_DATASET_CREATE), H5Pclose};
        DNDS_assert_info(group.value >= 0 && transfer.value >= 0 && access.value >= 0 && creation.value >= 0,
                         "Direct byte segment property creation failed");
        herr_t status = H5Pset_dxpl_mpio(transfer.value, collectiveDataRW || compression.Enabled() ? H5FD_MPIO_COLLECTIVE : H5FD_MPIO_INDEPENDENT);
        if (collectiveMetadataRW)
            status |= H5Pset_all_coll_metadata_ops(access.value, true);
        const hsize_t extent = hsize_t(global), maximum = chunksize > 0 ? H5S_UNLIMITED : extent;
        ByteH5Handle space{H5Screate_simple(1, &extent, &maximum), H5Sclose};
        if (chunksize > 0)
        {
            const hsize_t chunk = hsize_t(chunksize);
            status |= H5Pset_chunk(creation.value, 1, &chunk);
        }
        status |= compression.Apply(creation.value);
        DNDS_assert_info(status >= 0 && space.value >= 0, "Direct byte segment dataset configuration failed");
        ByteH5Handle dataset{H5Dcreate(group.value, name.c_str(), H5T_STD_U8LE, space.value, H5P_DEFAULT, creation.value, access.value), H5Dclose};
        DNDS_assert_info(dataset.value >= 0, "Direct byte segment dataset creation failed");
        const std::vector<ByteMemorySegment> empty;
        const auto &selected = offset == ArrayGlobalOffset_One && mpi.rank != 0 ? empty : segments;
        TransferByteSegments(dataset.value, false, data, memoryBytes, selected, start, count, transfer.value);
        if (!(offset == ArrayGlobalOffset_One))
        {
            std::array<index, 2> saved{start, global};
            H5_WriteDataset(group.value, (name + "::rank_offsets").c_str(), mpi.size + 1, mpi.rank, mpi.rank == mpi.size - 1 ? 2 : 1,
                            DNDS_H5T_INDEX(), DNDS_H5T_INDEX(), transfer.value, access.value, chunksize, compression, saved.data());
        }
    }

    void SerializerH5::ReadByteSegments(const std::string &name, uint8_t *data, index memoryBytes,
                                        const std::vector<ByteMemorySegment> &segments, ArrayGlobalOffset &offset)
    {
        ReadByteSelection(name, data, memoryBytes, segments, offset, nullptr);
    }
    void SerializerH5::ReadBytePattern(const std::string &name, uint8_t *data, index memoryBytes,
                                       const std::vector<ByteMemorySegment> &segments, const ByteFilePattern &pattern)
    {
        auto region = ArrayGlobalOffset{0, 0};
        ReadByteSelection(name, data, memoryBytes, segments, region, &pattern);
    }
    void SerializerH5::ReadByteSelection(const std::string &name, uint8_t *data, index memoryBytes,
                                         const std::vector<ByteMemorySegment> &segments, ArrayGlobalOffset &offset,
                                         const ByteFilePattern *pattern)
    {
        const index count = ValidateByteSegments(data, memoryBytes, segments);
        index fileEnd = 0;
        bool patternValid = true;
        try
        {
            if (pattern)
            {
                patternValid = pattern->SelectedBytes() == count;
                fileEnd = pattern->End();
                offset = ArrayGlobalOffset{count, pattern->offset};
            }
        }
        catch (...)
        {
            patternValid = false;
        }
        RowStartCheck(patternValid, "invalid direct byte file pattern or memory count mismatch");
        RowStartCheck(reading && (offset.isDist() || offset == ArrayGlobalOffset_One),
                      "Direct byte segment read requires a resolved byte window");
        RowStartCheck(RowStartSamePath(cP + "/" + name), "Direct byte segment read paths differ between ranks");
        ByteH5Handle group{GetGroupOfFileIfExist(h5file, reading, cP, collectiveMetadataRW), H5Gclose};
        ByteH5Handle transfer{H5Pcreate(H5P_DATASET_XFER), H5Pclose};
        ByteH5Handle access{H5Pcreate(H5P_DATASET_ACCESS), H5Pclose};
        DNDS_assert_info(group.value >= 0 && transfer.value >= 0 && access.value >= 0, "Direct byte segment properties could not be opened");
        herr_t status = H5Pset_dxpl_mpio(transfer.value, collectiveDataRW ? H5FD_MPIO_COLLECTIVE : H5FD_MPIO_INDEPENDENT);
        if (collectiveMetadataRW)
            status |= H5Pset_all_coll_metadata_ops(access.value, true);
        DNDS_assert_info(status >= 0, "Direct byte segment read configuration failed");
        ByteH5Handle dataset{H5Dopen(group.value, name.c_str(), access.value), H5Dclose};
        DNDS_assert_info(dataset.value >= 0, "Direct byte segment dataset open failed");
        ByteH5Handle space{H5Dget_space(dataset.value), H5Sclose};
        ByteH5Handle type{H5Dget_type(dataset.value), H5Tclose};
        DNDS_assert_info(space.value >= 0 && type.value >= 0, "Direct byte segment dataset space or type open failed");
        hsize_t extent = 0;
        const int dimensions = H5Sget_simple_extent_ndims(space.value);
        if (dimensions == 1)
            status = H5Sget_simple_extent_dims(space.value, &extent, nullptr);
        const index start = offset.isDist() ? offset.offset() : 0;
        RowStartCheck(status >= 0 && dimensions == 1 && extent <= hsize_t(std::numeric_limits<index>::max()) &&
                          H5Tget_class(type.value) == H5T_INTEGER && H5Tget_size(type.value) == 1 &&
                          H5Tget_sign(type.value) == H5T_SGN_NONE && hsize_t(start) <= extent &&
                          (pattern ? hsize_t(fileEnd) <= extent : hsize_t(count) <= extent - hsize_t(start)) && (!(offset == ArrayGlobalOffset_One) || hsize_t(count) == extent),
                      "Direct byte segment dataset type, extent or selected window is invalid");
        RowStartCheck(!offset.isDist() || offset.size() == count, "Direct byte segment count differs from the requested window");
        TransferByteSegments(dataset.value, true, data, memoryBytes, segments, start, count, transfer.value, pattern);
        if (offset.isDist())
            offset = ArrayGlobalOffset{count, start};
    }

    void SerializerH5::WriteUint8Array(const std::string &name, const uint8_t *data, index size, ArrayGlobalOffset offset)
    {
        WriteDataVector<uint8_t>(name, data, size, offset, chunksize, compression, h5file, reading, cP, mpi, commDup, collectiveMetadataRW, collectiveDataRW);
    }
    void SerializerH5::ReadUint8Array(const std::string &name, uint8_t *data, index &size, ArrayGlobalOffset &offset)
    {
        size_t size_size_t{0};
        if (data == nullptr)
        {
            ReadDataVector<uint8_t>(name, nullptr, size_size_t, offset, h5file, reading, cP, mpi, collectiveMetadataRW, collectiveDataRW);
            size = size_size_t; // todo: check overflow?
            DNDS_assert(!(offset == ArrayGlobalOffset_Unknown));
        }
        else
        {
            DNDS_assert(!(offset == ArrayGlobalOffset_Unknown));
            size_size_t = size;
            ReadDataVector<uint8_t>(name, data, size_size_t, offset, h5file, reading, cP, mpi, collectiveMetadataRW, collectiveDataRW);
        }
    }
}
