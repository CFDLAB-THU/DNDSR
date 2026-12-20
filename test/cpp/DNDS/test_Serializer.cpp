/**
 * @file test_Serializer.cpp
 * @brief Doctest-based unit tests for DNDS Serializer classes.
 *
 * Covers SerializerJSON (per-rank, no MPI needed for logic) and
 * SerializerH5 (parallel HDF5, requires MPI).  The JSON tests verify
 * scalar, vector, uint8 (with/without codec), path operations, and
 * shared-pointer deduplication.  The H5 tests verify scalar, vector,
 * distributed vector (non-uniform per-rank sizes), uint8 (two-pass read),
 * path operations, and string round-trips.
 *
 * @note H5 parallel I/O requires all MPI ranks to open the same file.
 * The TmpH5() helper broadcasts rank 0's PID so that the filename is
 * identical across all ranks.  FileGuard uses shared=true for H5 files
 * so only rank 0 deletes the file, followed by an MPI_Barrier.
 *
 * Build:  `cmake --build . -t dnds_test_serializer -j8`
 * Run:    `mpirun -np 1 ./dnds_test_serializer`  (JSON + H5 single rank)
 *         `mpirun -np 4 ./dnds_test_serializer`  (H5 distributed tests)
 *
 * @see @ref dnds_unit_tests for the full test-suite overview.
 * @test SerializerJSON scalar/vector/uint8/path/pointer round-trip,
 *       SerializerH5 scalar/vector/distributed/uint8/path/string round-trip.
 */

#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "DNDS/Serializer/SerializerJSON.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include "DNDS/Legacy/ArrayPair.hpp"
#include "DNDS/MPI/MPI.hpp"
#include <filesystem>
#include <numeric>
#include <algorithm>

using namespace DNDS;
namespace S = DNDS::Serializer;
namespace fs = std::filesystem;

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    doctest::Context ctx;
    ctx.applyCommandLine(argc, argv);
    int res = ctx.run();
    MPI_Finalize();
    return res;
}

// Helper: build a unique temp file name that won't collide across ranks or runs.
static std::string TmpJSON(const std::string &tag)
{
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    return fmt::format("__test_ser_{}_{}_r{}.json", tag, ::getpid(), rank);
}

static std::string TmpH5(const std::string &tag)
{
    // H5 parallel I/O requires ALL ranks to open the same file.
    // Broadcast rank 0's PID so the filename is identical everywhere.
    int pid = 0;
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0)
        pid = ::getpid();
    MPI_Bcast(&pid, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return fmt::format("__test_ser_{}_{}.h5", tag, pid);
}

// RAII guard that removes a file on destruction.
// For H5 files (shared across ranks), only rank 0 should remove.
struct FileGuard
{
    std::string path;
    bool ownerOnly; // if true, only rank 0 removes
    explicit FileGuard(std::string p, bool shared = false)
        : path(std::move(p)), ownerOnly(shared)
    {
    }
    ~FileGuard()
    {
        if (ownerOnly)
        {
            int rank = 0;
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            if (rank == 0)
                fs::remove(path);
            MPI_Barrier(MPI_COMM_WORLD);
        }
        else
        {
            fs::remove(path);
        }
    }
};

TEST_CASE("Audit batch 2: shared read cache owns output independently")
{
    MPIInfo mpi(MPI_COMM_WORLD);
    for (bool h5 : {false, true})
    {
        auto path = h5 ? TmpH5("audit_owned") : TmpJSON("audit_owned");
        FileGuard guard(path, h5);
        S::SerializerBaseSSP ser;
        if (h5)
            ser = std::make_shared<S::SerializerH5>(mpi);
        else
            ser = std::make_shared<S::SerializerJSON>();
        auto indices = std::make_shared<host_device_vector<DNDS::index>>(2, 42);
        auto rows = std::make_shared<host_device_vector<DNDS::rowsize>>(2, 17);
        ser->OpenFile(path, false);
        for (const char *name : {"a", "b", "c"})
            ser->WriteSharedIndexVector(name, indices, S::ArrayGlobalOffset_Parts);
        for (const char *name : {"r", "s"})
            ser->WriteSharedRowsizeVector(name, rows, S::ArrayGlobalOffset_Parts);
        ser->CloseFile();
        for (int session = 0; session < 2; ++session)
        {
            ser->OpenFile(path, true);
            auto offset = S::ArrayGlobalOffset_Unknown;
            ssp<host_device_vector<DNDS::index>> first, second;
            ser->ReadSharedIndexVector("a", first, offset);
            first = std::make_shared<host_device_vector<DNDS::index>>(2, 777);
            offset = S::ArrayGlobalOffset_Unknown;
            ser->ReadSharedIndexVector("b", second, offset);
            REQUIRE(second->size() == 2);
            CHECK((*second)[0] == 42);
            second.reset();
            offset = S::ArrayGlobalOffset_Unknown;
            ser->ReadSharedIndexVector("c", second, offset);
            CHECK((*second)[0] == 42);
            ssp<host_device_vector<DNDS::rowsize>> r, s;
            offset = S::ArrayGlobalOffset_Unknown;
            ser->ReadSharedRowsizeVector("r", r, offset);
            r = std::make_shared<host_device_vector<DNDS::rowsize>>(2, 888);
            offset = S::ArrayGlobalOffset_Unknown;
            ser->ReadSharedRowsizeVector("s", s, offset);
            REQUIRE(s->size() == 2);
            CHECK((*s)[0] == 17);
            offset = S::ArrayGlobalOffset_Unknown;
            CHECK_THROWS(ser->ReadSharedRowsizeVector("a", s, offset));
            ser->CloseFile();
        }
    }
}

TEST_CASE("Audit batch 2: HDF5 shared reads respect regions and offsets")
{
    MPIInfo mpi(MPI_COMM_WORLD);
    auto path = TmpH5("audit_region");
    FileGuard guard(path, true);
    S::SerializerH5 ser(mpi);
    auto values = std::make_shared<host_device_vector<DNDS::index>>(2);
    (*values)[0] = mpi.rank * 10 + 42;
    (*values)[1] = mpi.rank * 10 + 99;
    ser.OpenFile(path, false);
    ser.WriteSharedIndexVector("a", values, S::ArrayGlobalOffset_Parts);
    ser.WriteSharedIndexVector("b", values, S::ArrayGlobalOffset_Parts);
    ser.CloseFile();
    ser.OpenFile(path, true);
    ssp<host_device_vector<DNDS::index>> a, b, c;
    auto offset = S::ArrayGlobalOffset{1, mpi.rank * 2};
    ser.ReadSharedIndexVector("a", a, offset);
    offset = S::ArrayGlobalOffset{1, mpi.rank * 2 + 1};
    ser.ReadSharedIndexVector("b", b, offset);
    CHECK((*a)[0] == mpi.rank * 10 + 42);
    CHECK((*b)[0] == mpi.rank * 10 + 99);
    offset = S::ArrayGlobalOffset_Unknown;
    ser.ReadSharedIndexVector("a", c, offset);
    CHECK(offset == S::ArrayGlobalOffset(2, mpi.rank * 2));
    REQUIRE(c->size() == 2);
    CHECK((*c)[1] == mpi.rank * 10 + 99);
    auto saved = c;
    offset = S::ArrayGlobalOffset_Unknown;
    ser.ReadSharedIndexVector("b", c, offset);
    CHECK(offset == S::ArrayGlobalOffset(2, mpi.rank * 2));
    CHECK(c == saved);
    // Only rank zero has a cached region: all ranks must still participate.
    offset = S::ArrayGlobalOffset{mpi.rank == 0 ? 1 : 0, mpi.rank * 2};
    ser.ReadSharedIndexVector("b", c, offset);
    CHECK(c->size() == (mpi.rank == 0 ? 1 : 0));
    ser.CloseFile();
}

TEST_CASE("Audit batch 2: repeated distributed CSR reads retain global offsets")
{
    MPIInfo mpi(MPI_COMM_WORLD);
    auto path = TmpH5("audit_csr_reread");
    FileGuard guard(path, true);
    auto ser = std::make_shared<S::SerializerH5>(mpi);
    ParArray<DNDS::index, NonUniformSize> source(mpi), first(mpi), second(mpi);
    source.Resize(1);
    source.ResizeRow(0, 2);
    source(0, 0) = 100 + mpi.rank * 10;
    source(0, 1) = 101 + mpi.rank * 10;
    source.Compress();
    ser->OpenFile(path, false);
    source.WriteSerializer(ser, "array", S::ArrayGlobalOffset_Parts);
    ser->CloseFile();
    ser->OpenFile(path, true);
    auto offset = S::ArrayGlobalOffset_Unknown;
    first.ReadSerializer(ser, "array", offset);
    offset = S::ArrayGlobalOffset_Unknown;
    second.ReadSerializer(ser, "array", offset);
    CHECK(first(0, 0) == 100 + mpi.rank * 10);
    CHECK(second(0, 0) == first(0, 0));
    CHECK(second(0, 1) == first(0, 1));
    ser->CloseFile();
}

TEST_CASE("CSR sharing: array round trip retains shared structure")
{
    MPIInfo mpi(MPI_COMM_WORLD);
    for (bool h5 : {false, true})
    {
        auto path = h5 ? TmpH5("csr_shared") : TmpJSON("csr_shared");
        FileGuard guard(path, h5);
        S::SerializerBaseSSP ser;
        if (h5)
            ser = std::make_shared<S::SerializerH5>(mpi);
        else
            ser = std::make_shared<S::SerializerJSON>();
        ParArray<DNDS::index, NonUniformSize> source(mpi), alias(mpi);
        source.Resize(2, [](DNDS::index i)
                      { return DNDS::rowsize(i + 2); });
        for (DNDS::index i = 0; i < 2; ++i)
            for (DNDS::rowsize j = 0; j < source.RowSize(i); ++j)
                source(i, j) = 100 * mpi.rank + 10 * i + j;
        alias.clone(source);
        REQUIRE(source.getRowStart() == alias.getRowStart());
        ser->OpenFile(path, false);
        source.WriteSerializer(ser, "a", S::ArrayGlobalOffset_Parts);
        alias.WriteSerializer(ser, "b", S::ArrayGlobalOffset_Parts);
        ser->CloseFile();
        ssp<const host_device_vector<DNDS::index>> previous;
        for (int session = 0; session < 2; ++session)
        {
            ser->OpenFile(path, true);
            ParArray<DNDS::index, NonUniformSize> a(mpi), b(mpi), again(mpi);
            auto offset = S::ArrayGlobalOffset_Unknown;
            a.ReadSerializer(ser, "a", offset);
            offset = S::ArrayGlobalOffset_Unknown;
            b.ReadSerializer(ser, "b", offset);
            offset = S::ArrayGlobalOffset_Unknown;
            again.ReadSerializer(ser, "a", offset);
            CHECK(a.getRowStart() == b.getRowStart());
            CHECK(a.getRowStart() == again.getRowStart());
            CHECK(a.getRowStart() != previous);
            for (DNDS::index i = 0; i < 2; ++i)
                for (DNDS::rowsize j = 0; j < source.RowSize(i); ++j)
                    CHECK(b(i, j) == source(i, j));
            previous = b.getRowStart();
            a.Decompress();
            a.ResizeRow(0, 4);
            a.Compress();
            CHECK(a.getRowStart() != b.getRowStart());
            CHECK(b.RowSize(0) == 2);
            ser->CloseFile();
            CHECK(previous->at(2) == 5);
        }
    }
}

// Expose only cache eviction to reproduce unequal per-rank cache histories.
class RowStartCacheProbe : public S::SerializerH5
{
public:
    using S::SerializerH5::SerializerH5;
    void ForgetDecoded() { rowStartReads.clear(); }
};

TEST_CASE("CSR sharing: explicit API separates raw values and rejects changed slices")
{
    MPIInfo mpi(MPI_COMM_WORLD);
    auto path = TmpH5("csr_api");
    FileGuard guard(path, true);
    RowStartCacheProbe ser(mpi);
    ser.SetCollectiveRW(true, true);
    auto local = std::make_shared<host_device_vector<DNDS::index>>(3);
    (*local)[0] = 0;
    (*local)[1] = 2;
    (*local)[2] = 5;
    ser.OpenFile(path, false);
    ser.WriteSharedRowStartVector("a", local, {5, mpi.rank * 5});
    ser.WriteSharedRowStartVector("b", local, {5, mpi.rank * 5});
    CHECK_THROWS(ser.WriteSharedRowStartVector("bad", local, {5, mpi.rank * 5 + (mpi.rank == 0)}));
    CHECK((*local)[0] == 0);
    CHECK((*local)[2] == 5);
    ser.CloseFile();
    ser.OpenFile(path, true);
    std::string ref;
    ser.ReadString("b::ref", ref);
    CHECK(ref == "/a");
    ssp<host_device_vector<DNDS::index>> raw, decoded, alias;
    auto region = S::ArrayGlobalOffset{3, mpi.rank * 2};
    ser.ReadSharedIndexVector("b", raw, region);
    CHECK((*raw)[0] == mpi.rank * 5);
    auto data = ser.ReadSharedRowStartVector("a", decoded, {2, mpi.rank * 2});
    CHECK(data == S::ArrayGlobalOffset(5, mpi.rank * 5));
    CHECK(decoded != raw);
    CHECK((*decoded)[0] == 0);
    CHECK((*raw)[0] == mpi.rank * 5);
    data = ser.ReadSharedRowStartVector("b", alias, {2, mpi.rank * 2});
    CHECK(alias == decoded);
    CHECK(data == S::ArrayGlobalOffset(5, mpi.rank * 5));
    // A mismatch on just one rank must throw on every rank, before data I/O.
    CHECK_THROWS(ser.ReadSharedRowStartVector("b", alias, {mpi.rank == 0 ? 1 : 2, mpi.rank * 2}));
    CHECK(alias == decoded);
    if (mpi.rank != 0)
        ser.ForgetDecoded();
    data = ser.ReadSharedRowStartVector("b", alias, {2, mpi.rank * 2});
    CHECK(data == S::ArrayGlobalOffset(5, mpi.rank * 5));
    if (mpi.rank == 0)
        CHECK(alias == decoded); // a remote miss must not replace our allocation
    region = S::ArrayGlobalOffset{3, mpi.rank * 2};
    ser.ReadSharedIndexVector("a", raw, region);
    CHECK((*raw)[0] == mpi.rank * 5);
    ser.CloseFile();
    CHECK((*decoded)[2] == 5);
    ser.OpenFile(path, true);
    // Different slices are permitted in a new session, not in the previous one.
    data = ser.ReadSharedRowStartVector("b", alias, {1, mpi.rank * 2 + 1});
    CHECK(data == S::ArrayGlobalOffset(3, mpi.rank * 5 + 2));
    CHECK(alias != decoded);
    CHECK((*alias)[1] == 3);
    ser.CloseFile();
}

TEST_CASE("CSR sharing: empty ranks retain their terminal offset")
{
    MPIInfo mpi(MPI_COMM_WORLD);
    for (int owner : {-1, 0, mpi.size - 1})
    {
        auto path = TmpH5("csr_empty_" + std::to_string(owner));
        FileGuard guard(path, true);
        auto ser = std::make_shared<S::SerializerH5>(mpi);
        ser->SetCollectiveRW(true, true);
        ParArray<DNDS::index, NonUniformSize> source(mpi), a(mpi), b(mpi);
        source.Resize(mpi.rank == owner ? 1 : 0, [](DNDS::index)
                      { return DNDS::rowsize(2); });
        if (mpi.rank == owner)
            source(0, 0) = 41, source(0, 1) = 42;
        ser->OpenFile(path, false);
        source.WriteSerializer(ser, "a", S::ArrayGlobalOffset_Parts);
        source.WriteSerializer(ser, "b", S::ArrayGlobalOffset_Parts);
        ser->CloseFile();
        ser->OpenFile(path, true);
        auto offset = S::ArrayGlobalOffset_Unknown;
        a.ReadSerializer(ser, "a", offset);
        offset = S::ArrayGlobalOffset_Unknown;
        b.ReadSerializer(ser, "b", offset);
        CHECK(a.getRowStart() == b.getRowStart());
        REQUIRE(a.getRowStart()->size() == size_t(a.Size() + 1));
        CHECK(a.getRowStart()->at(0) == 0);
        if (mpi.rank == owner)
            CHECK(b(0, 1) == 42);
        ser->CloseFile();
    }
}

TEST_CASE("CSR sharing: mixed writer identities do not create inconsistent references")
{
    MPIInfo mpi(MPI_COMM_WORLD);
    auto path = TmpH5("csr_mixed");
    FileGuard guard(path, true);
    S::SerializerH5 ser(mpi);
    auto a = std::make_shared<host_device_vector<DNDS::index>>(2);
    (*a)[0] = 0;
    (*a)[1] = 2;
    auto b = std::make_shared<host_device_vector<DNDS::index>>(*a);
    ser.OpenFile(path, false);
    ser.WriteSharedRowStartVector("a", a, {2, mpi.rank * 2});
    ser.WriteSharedRowStartVector("b", b, {2, mpi.rank * 2});
    // All ranks have a hit, but their candidate reference paths differ.
    ser.WriteSharedRowStartVector("c", mpi.rank == 0 ? a : b, {2, mpi.rank * 2});
    ser.CloseFile();
    ser.OpenFile(path, true);
    ssp<host_device_vector<DNDS::index>> c;
    auto data = ser.ReadSharedRowStartVector("c", c, {1, mpi.rank});
    CHECK(data == S::ArrayGlobalOffset(2, mpi.rank * 2));
    CHECK((*c)[1] == 2);
    ser.CloseFile();
}

TEST_CASE("CSR sharing: reads legacy raw-vector row-start encoding")
{
    MPIInfo mpi(MPI_COMM_WORLD);
    auto path = TmpH5("csr_legacy");
    FileGuard guard(path, true);
    S::SerializerH5 ser(mpi);
    ser.SetCollectiveRW(true, true);
    // Legacy ParArray wrote nRows entries except for the final rank's sentinel.
    auto global = std::make_shared<host_device_vector<DNDS::index>>(mpi.rank == mpi.size - 1 ? 2 : 1);
    (*global)[0] = mpi.rank * 3;
    if (mpi.rank == mpi.size - 1)
        (*global)[1] = mpi.size * 3;
    ser.OpenFile(path, false);
    ser.WriteSharedIndexVector("a", global, S::ArrayGlobalOffset_Parts);
    ser.WriteSharedIndexVector("b", global, S::ArrayGlobalOffset_Parts);
    ser.CloseFile();
    ser.OpenFile(path, true);
    ssp<host_device_vector<DNDS::index>> a, b;
    auto data = ser.ReadSharedRowStartVector("a", a, {1, mpi.rank});
    CHECK(data == S::ArrayGlobalOffset(3, mpi.rank * 3));
    data = ser.ReadSharedRowStartVector("b", b, {1, mpi.rank});
    CHECK(data == S::ArrayGlobalOffset(3, mpi.rank * 3));
    CHECK(a == b);
    CHECK((*a)[0] == 0);
    CHECK((*a)[1] == 3);
    ser.CloseFile();
}

// ===================================================================
// SerializerJSON — scalar round-trip
// ===================================================================
TEST_CASE("SerializerJSON scalar round-trip" * doctest::test_suite("rank-local"))
{
    std::string fname = TmpJSON("scalar");
    FileGuard guard(fname);

    // --- Write ---
    {
        S::SerializerJSON ser;
        ser.OpenFile(fname, false);
        ser.CreatePath("/test");
        ser.GoToPath("/test");

        ser.WriteInt("myInt", 42);
        ser.WriteIndex("myIdx", 123456789LL);
        ser.WriteReal("myReal", 3.14);
        ser.WriteString("myStr", "hello");

        ser.CloseFile();
    }
    // --- Read back and verify ---
    {
        S::SerializerJSON ser;
        ser.OpenFile(fname, true);
        ser.GoToPath("/test");

        int rInt = 0;
        DNDS::index rIdx = 0;
        DNDS::real rReal = 0.0;
        std::string rStr;
        ser.ReadInt("myInt", rInt);
        ser.ReadIndex("myIdx", rIdx);
        ser.ReadReal("myReal", rReal);
        ser.ReadString("myStr", rStr);
        ser.CloseFile();

        CHECK(rInt == 42);
        CHECK(rIdx == 123456789LL);
        CHECK(rReal == doctest::Approx(3.14));
        CHECK(rStr == "hello");
    }
}

// ===================================================================
// ArrayPair redistribute — same np round-trip
// ===================================================================
TEST_CASE("ArrayPair redistribute — same np round-trip")
{
    MPIInfo mpi(MPI_COMM_WORLD);
    std::string fname = TmpH5("h5_redist");
    FileGuard guard(fname, true);

    DNDS::index nLocal = 100 + mpi.rank * 13;
    std::vector<DNDS::index> origIndex(nLocal);
    {
        DNDS::index globalOffset = 0;
        for (int r = 0; r < mpi.rank; r++)
            globalOffset += 100 + r * 13;
        for (DNDS::index i = 0; i < nLocal; i++)
            origIndex[i] = globalOffset + (nLocal - 1 - i);
    }

    {
        using TArray = ParArray<DNDS::real, 3>;
        using TPair = ArrayPair<TArray>;
        TPair pair;
        pair.InitPair("redist::pair", mpi);
        pair.father->Resize(nLocal);
        pair.son->Resize(0);
        for (DNDS::index i = 0; i < nLocal; i++)
            for (DNDS::rowsize j = 0; j < 3; j++)
                pair.father->operator()(i, j) = DNDS::real(origIndex[i]) * 10.0 + DNDS::real(j);
        auto ser = std::make_shared<S::SerializerH5>(mpi);
        ser->OpenFile(fname, false);
        pair.WriteSerialize(ser, "data", origIndex, false, false);
        ser->CloseFile();
    }
    MPI_Barrier(MPI_COMM_WORLD);
    {
        using TArray = ParArray<DNDS::real, 3>;
        using TPair = ArrayPair<TArray>;
        TPair pair;
        pair.InitPair("redist::readPair", mpi);
        pair.father->Resize(nLocal);
        pair.son->Resize(0);
        auto ser = std::make_shared<S::SerializerH5>(mpi);
        ser->OpenFile(fname, true);
        pair.ReadSerializeRedistributed(ser, "data", origIndex);
        ser->CloseFile();
        for (DNDS::index i = 0; i < nLocal; i++)
            for (DNDS::rowsize j = 0; j < 3; j++)
                CHECK(pair.father->operator()(i, j) == doctest::Approx(DNDS::real(origIndex[i]) * 10.0 + DNDS::real(j)));
    }
}

TEST_CASE("ArrayPair redistribute — shuffled partition same np")
{
    MPIInfo mpi(MPI_COMM_WORLD);
    std::string fname = TmpH5("h5_redist_shuffle");
    FileGuard guard(fname, true);

    DNDS::index nLocal = 50 + mpi.rank * 7;
    DNDS::index nGlobal = 0;
    {
        DNDS::index tmp = nLocal;
        MPI::Allreduce(&tmp, &nGlobal, 1, DNDS_MPI_INDEX, MPI_SUM, mpi.comm);
    }

    std::vector<DNDS::index> writeOrigIndex(nLocal);
    {
        DNDS::index globalOffset = 0;
        for (int r = 0; r < mpi.rank; r++)
            globalOffset += 50 + r * 7;
        for (DNDS::index i = 0; i < nLocal; i++)
            writeOrigIndex[i] = globalOffset + i;
    }

    {
        using TArray = ParArray<DNDS::real, 2>;
        using TPair = ArrayPair<TArray>;
        TPair pair;
        pair.InitPair("redistShuf::pair", mpi);
        pair.father->Resize(nLocal);
        pair.son->Resize(0);
        for (DNDS::index i = 0; i < nLocal; i++)
            for (DNDS::rowsize j = 0; j < 2; j++)
                pair.father->operator()(i, j) = DNDS::real(writeOrigIndex[i]) * 100.0 + DNDS::real(j);
        auto ser = std::make_shared<S::SerializerH5>(mpi);
        ser->OpenFile(fname, false);
        pair.WriteSerialize(ser, "data", writeOrigIndex, false, false);
        ser->CloseFile();
    }
    MPI_Barrier(MPI_COMM_WORLD);
    {
        std::vector<DNDS::index> readOrigIndex(nLocal);
        {
            DNDS::index globalEndOffset = nGlobal;
            for (int r = 0; r < mpi.rank; r++)
                globalEndOffset -= (50 + r * 7);
            for (DNDS::index i = 0; i < nLocal; i++)
                readOrigIndex[i] = globalEndOffset - nLocal + i;
        }
        using TArray = ParArray<DNDS::real, 2>;
        using TPair = ArrayPair<TArray>;
        TPair pair;
        pair.InitPair("redistShuf::readPair", mpi);
        pair.father->Resize(nLocal);
        pair.son->Resize(0);
        auto ser = std::make_shared<S::SerializerH5>(mpi);
        ser->OpenFile(fname, true);
        pair.ReadSerializeRedistributed(ser, "data", readOrigIndex);
        ser->CloseFile();
        for (DNDS::index i = 0; i < nLocal; i++)
            for (DNDS::rowsize j = 0; j < 2; j++)
                CHECK(pair.father->operator()(i, j) == doctest::Approx(DNDS::real(readOrigIndex[i]) * 100.0 + DNDS::real(j)));
    }
}

// ===================================================================
// Parametric redistribution tests (type x layout x row-size)
// ===================================================================

template <class T>
T MakeTestValue(DNDS::index origIdx, DNDS::rowsize col)
{
    return static_cast<T>(origIdx * 100 + col * 3 + 7);
}

static int g_redist_ctr = 0;
static std::string NextTag() { return "rd_" + std::to_string(g_redist_ctr++); }

static void BuildSeqOrig(std::vector<DNDS::index> &v, DNDS::index n, int rank,
                         std::function<DNDS::index(int)> nFor)
{
    v.resize(n);
    DNDS::index off = 0;
    for (int r = 0; r < rank; r++)
        off += nFor(r);
    for (DNDS::index i = 0; i < n; i++)
        v[i] = off + i;
}

static void BuildRevOrig(std::vector<DNDS::index> &v, DNDS::index n,
                         DNDS::index nGlobal, int rank,
                         std::function<DNDS::index(int)> nFor)
{
    v.resize(n);
    DNDS::index end = nGlobal;
    for (int r = 0; r < rank; r++)
        end -= nFor(r);
    for (DNDS::index i = 0; i < n; i++)
        v[i] = end - n + i;
}

struct LayoutStaticFixed
{
};
struct LayoutDynamic
{
};
struct LayoutCSR
{
};

template <class T, class Layout, DNDS::rowsize RS>
struct RedistTag
{
    using type = T;
    using layout = Layout;
    static constexpr DNDS::rowsize rs = RS;
};

#define REDIST_TAG_STR(T, L, RS) TYPE_TO_STRING(RedistTag<T, L, RS>)
REDIST_TAG_STR(DNDS::real, LayoutStaticFixed, 1);
REDIST_TAG_STR(DNDS::real, LayoutStaticFixed, 3);
REDIST_TAG_STR(DNDS::real, LayoutStaticFixed, 7);
REDIST_TAG_STR(DNDS::real, LayoutDynamic, 1);
REDIST_TAG_STR(DNDS::real, LayoutDynamic, 3);
REDIST_TAG_STR(DNDS::real, LayoutDynamic, 7);
REDIST_TAG_STR(DNDS::real, LayoutCSR, 0);
REDIST_TAG_STR(DNDS::index, LayoutStaticFixed, 1);
REDIST_TAG_STR(DNDS::index, LayoutStaticFixed, 3);
REDIST_TAG_STR(DNDS::index, LayoutStaticFixed, 7);
REDIST_TAG_STR(DNDS::index, LayoutDynamic, 1);
REDIST_TAG_STR(DNDS::index, LayoutDynamic, 3);
REDIST_TAG_STR(DNDS::index, LayoutDynamic, 7);
REDIST_TAG_STR(DNDS::index, LayoutCSR, 0);
REDIST_TAG_STR(uint16_t, LayoutStaticFixed, 1);
REDIST_TAG_STR(uint16_t, LayoutStaticFixed, 3);
REDIST_TAG_STR(uint16_t, LayoutStaticFixed, 7);
REDIST_TAG_STR(uint16_t, LayoutDynamic, 1);
REDIST_TAG_STR(uint16_t, LayoutDynamic, 3);
REDIST_TAG_STR(uint16_t, LayoutDynamic, 7);
REDIST_TAG_STR(uint16_t, LayoutCSR, 0);
REDIST_TAG_STR(int32_t, LayoutStaticFixed, 1);
REDIST_TAG_STR(int32_t, LayoutStaticFixed, 3);
REDIST_TAG_STR(int32_t, LayoutStaticFixed, 7);
REDIST_TAG_STR(int32_t, LayoutDynamic, 1);
REDIST_TAG_STR(int32_t, LayoutDynamic, 3);
REDIST_TAG_STR(int32_t, LayoutDynamic, 7);
REDIST_TAG_STR(int32_t, LayoutCSR, 0);
REDIST_TAG_STR(uint8_t, LayoutStaticFixed, 1);
REDIST_TAG_STR(uint8_t, LayoutStaticFixed, 3);
REDIST_TAG_STR(uint8_t, LayoutStaticFixed, 7);
REDIST_TAG_STR(uint8_t, LayoutDynamic, 1);
REDIST_TAG_STR(uint8_t, LayoutDynamic, 3);
REDIST_TAG_STR(uint8_t, LayoutDynamic, 7);
REDIST_TAG_STR(uint8_t, LayoutCSR, 0);
#undef REDIST_TAG_STR

#define REDIST_ALL_TAGS                                                                     \
    RedistTag<DNDS::real, LayoutStaticFixed, 1>, RedistTag<DNDS::real, LayoutDynamic, 3>,   \
        RedistTag<DNDS::real, LayoutCSR, 0>,                                                \
        RedistTag<DNDS::index, LayoutStaticFixed, 3>, RedistTag<DNDS::index, LayoutCSR, 0>, \
        RedistTag<uint16_t, LayoutDynamic, 7>,                                              \
        RedistTag<int32_t, LayoutStaticFixed, 1>,                                           \
        RedistTag<uint8_t, LayoutStaticFixed, 3>, RedistTag<uint8_t, LayoutCSR, 0>

TEST_CASE_TEMPLATE("redistribute", Tag, REDIST_ALL_TAGS)
{
    using T = typename Tag::type;
    using L = typename Tag::layout;
    constexpr DNDS::rowsize RS = Tag::rs;

    MPIInfo mpi(MPI_COMM_WORLD);

    for (DNDS::index baseSize : {5, 40})
    {
        CAPTURE(baseSize);
        std::string fname = TmpH5(NextTag());
        FileGuard guard(fname, true);

        auto nLocalFor = [baseSize](int r) -> DNDS::index
        { return baseSize + r * 9; };
        DNDS::index nLocal = nLocalFor(mpi.rank);
        DNDS::index nGlobal = 0;
        {
            DNDS::index tmp = nLocal;
            MPI::Allreduce(&tmp, &nGlobal, 1, DNDS_MPI_INDEX, MPI_SUM, mpi.comm);
        }

        auto csrRowSize = [](DNDS::index origIdx) -> DNDS::rowsize
        { return DNDS::rowsize(1 + origIdx % 7); };

        std::vector<DNDS::index> writeOrig;
        BuildSeqOrig(writeOrig, nLocal, mpi.rank, nLocalFor);

        // ---- Write ----
        if constexpr (std::is_same_v<L, LayoutStaticFixed>)
        {
            using TArray = ParArray<T, RS>;
            using TPair = ArrayPair<TArray>;
            TPair pair;
            pair.InitPair("rd::wPair", mpi);
            pair.father->Resize(nLocal);
            pair.son->Resize(0);
            for (DNDS::index i = 0; i < nLocal; i++)
                for (DNDS::rowsize j = 0; j < RS; j++)
                    pair.father->operator()(i, j) = MakeTestValue<T>(writeOrig[i], j);
            auto ser = std::make_shared<S::SerializerH5>(mpi);
            ser->OpenFile(fname, false);
            pair.WriteSerialize(ser, "data", writeOrig, false, false);
            ser->CloseFile();
        }
        else if constexpr (std::is_same_v<L, LayoutDynamic>)
        {
            using TArray = ParArray<T, DynamicSize>;
            using TPair = ArrayPair<TArray>;
            TPair pair;
            pair.InitPair("rd::wPair", mpi);
            pair.father->Resize(nLocal, RS);
            pair.son->Resize(0, RS);
            for (DNDS::index i = 0; i < nLocal; i++)
                for (DNDS::rowsize j = 0; j < RS; j++)
                    pair.father->operator()(i, j) = MakeTestValue<T>(writeOrig[i], j);
            auto ser = std::make_shared<S::SerializerH5>(mpi);
            ser->OpenFile(fname, false);
            pair.WriteSerialize(ser, "data", writeOrig, false, false);
            ser->CloseFile();
        }
        else
        {
            using TArray = ParArray<T, NonUniformSize>;
            using TPair = ArrayPair<TArray>;
            TPair pair;
            pair.InitPair("rd::wPair", mpi);
            pair.father->Resize(nLocal);
            pair.son->Resize(0);
            for (DNDS::index i = 0; i < nLocal; i++)
                pair.father->ResizeRow(i, csrRowSize(writeOrig[i]));
            pair.father->Compress();
            for (DNDS::index i = 0; i < nLocal; i++)
                for (DNDS::rowsize j = 0; j < pair.father->RowSize(i); j++)
                    pair.father->operator()(i, j) = MakeTestValue<T>(writeOrig[i], j);
            auto ser = std::make_shared<S::SerializerH5>(mpi);
            ser->OpenFile(fname, false);
            pair.WriteSerialize(ser, "data", writeOrig, false, false);
            ser->CloseFile();
        }
        MPI_Barrier(MPI_COMM_WORLD);

        // ---- Read with reversed partition ----
        std::vector<DNDS::index> readOrig;
        BuildRevOrig(readOrig, nLocal, nGlobal, mpi.rank, nLocalFor);

        if constexpr (std::is_same_v<L, LayoutStaticFixed>)
        {
            using TArray = ParArray<T, RS>;
            using TPair = ArrayPair<TArray>;
            TPair pair;
            pair.InitPair("rd::rPair", mpi);
            pair.father->Resize(nLocal);
            pair.son->Resize(0);
            auto ser = std::make_shared<S::SerializerH5>(mpi);
            ser->OpenFile(fname, true);
            pair.ReadSerializeRedistributed(ser, "data", readOrig);
            ser->CloseFile();
            for (DNDS::index i = 0; i < nLocal; i++)
                for (DNDS::rowsize j = 0; j < RS; j++)
                    CHECK(pair.father->operator()(i, j) == MakeTestValue<T>(readOrig[i], j));
        }
        else if constexpr (std::is_same_v<L, LayoutDynamic>)
        {
            using TArray = ParArray<T, DynamicSize>;
            using TPair = ArrayPair<TArray>;
            TPair pair;
            pair.InitPair("rd::rPair", mpi);
            pair.father->Resize(nLocal, RS);
            pair.son->Resize(0, RS);
            auto ser = std::make_shared<S::SerializerH5>(mpi);
            ser->OpenFile(fname, true);
            pair.ReadSerializeRedistributed(ser, "data", readOrig);
            ser->CloseFile();
            for (DNDS::index i = 0; i < nLocal; i++)
                for (DNDS::rowsize j = 0; j < RS; j++)
                    CHECK(pair.father->operator()(i, j) == MakeTestValue<T>(readOrig[i], j));
        }
        else
        {
            using TArray = ParArray<T, NonUniformSize>;
            using TPair = ArrayPair<TArray>;
            TPair pair;
            pair.InitPair("rd::rPair", mpi);
            pair.father->Resize(nLocal);
            pair.son->Resize(0);
            auto ser = std::make_shared<S::SerializerH5>(mpi);
            ser->OpenFile(fname, true);
            pair.ReadSerializeRedistributed(ser, "data", readOrig);
            ser->CloseFile();
            for (DNDS::index i = 0; i < nLocal; i++)
            {
                CHECK(pair.father->RowSize(i) == csrRowSize(readOrig[i]));
                for (DNDS::rowsize j = 0; j < csrRowSize(readOrig[i]); j++)
                    CHECK(pair.father->operator()(i, j) == MakeTestValue<T>(readOrig[i], j));
            }
        }
    } // for baseSize
}

// ===================================================================
// Different-np redistribution test (all types, layouts, sizes)
// ===================================================================
// Writes data using a subset of ranks (npWrite), reads back with all ranks.
// Reuses the same REDIST_ALL_TAGS cross-product as same-np tests.
// Requires world np >= 3. Runtime loop over npWrite and baseSize.

template <class T, class L, DNDS::rowsize RS>
void TestDifferentNp(int npWrite, DNDS::index baseSize)
{
    MPIInfo worldMpi(MPI_COMM_WORLD);
    if (worldMpi.size < 3)
        return;
    DNDS_assert(npWrite >= 1 && npWrite < worldMpi.size);

    auto csrRowSize = [](DNDS::index origIdx) -> DNDS::rowsize
    { return DNDS::rowsize(1 + origIdx % 7); };

    std::string fname = TmpH5(NextTag());
    FileGuard guard(fname, true);

    // --- Write phase: only first npWrite ranks ---
    DNDS::index nGlobalWrite = 0;
    {
        int color = (worldMpi.rank < npWrite) ? 0 : MPI_UNDEFINED;
        MPI_Comm writeComm = MPI_COMM_NULL;
        MPI_Comm_split(MPI_COMM_WORLD, color, worldMpi.rank, &writeComm);

        // Compute nGlobalWrite on all ranks
        for (int r = 0; r < npWrite; r++)
            nGlobalWrite += baseSize + r * 7;

        if (writeComm != MPI_COMM_NULL)
        {
            MPIInfo writeMpi(writeComm);
            auto nLocalFor = [baseSize](int r) -> DNDS::index
            { return baseSize + r * 7; };
            DNDS::index nLocal = nLocalFor(writeMpi.rank);

            std::vector<DNDS::index> writeOrig;
            BuildSeqOrig(writeOrig, nLocal, writeMpi.rank, nLocalFor);

            if constexpr (std::is_same_v<L, LayoutStaticFixed>)
            {
                using TArray = ParArray<T, RS>;
                using TPair = ArrayPair<TArray>;
                TPair pair;
                pair.InitPair("rdNp::wPair", writeMpi);
                pair.father->Resize(nLocal);
                pair.son->Resize(0);
                for (DNDS::index i = 0; i < nLocal; i++)
                    for (DNDS::rowsize j = 0; j < RS; j++)
                        pair.father->operator()(i, j) = MakeTestValue<T>(writeOrig[i], j);
                auto ser = std::make_shared<S::SerializerH5>(writeMpi);
                ser->OpenFile(fname, false);
                pair.WriteSerialize(ser, "data", writeOrig, false, false);
                ser->CloseFile();
            }
            else if constexpr (std::is_same_v<L, LayoutDynamic>)
            {
                using TArray = ParArray<T, DynamicSize>;
                using TPair = ArrayPair<TArray>;
                TPair pair;
                pair.InitPair("rdNp::wPair", writeMpi);
                pair.father->Resize(nLocal, RS);
                pair.son->Resize(0, RS);
                for (DNDS::index i = 0; i < nLocal; i++)
                    for (DNDS::rowsize j = 0; j < RS; j++)
                        pair.father->operator()(i, j) = MakeTestValue<T>(writeOrig[i], j);
                auto ser = std::make_shared<S::SerializerH5>(writeMpi);
                ser->OpenFile(fname, false);
                pair.WriteSerialize(ser, "data", writeOrig, false, false);
                ser->CloseFile();
            }
            else // CSR
            {
                using TArray = ParArray<T, NonUniformSize>;
                using TPair = ArrayPair<TArray>;
                TPair pair;
                pair.InitPair("rdNp::wPair", writeMpi);
                pair.father->Resize(nLocal);
                pair.son->Resize(0);
                for (DNDS::index i = 0; i < nLocal; i++)
                    pair.father->ResizeRow(i, csrRowSize(writeOrig[i]));
                pair.father->Compress();
                for (DNDS::index i = 0; i < nLocal; i++)
                    for (DNDS::rowsize j = 0; j < pair.father->RowSize(i); j++)
                        pair.father->operator()(i, j) = MakeTestValue<T>(writeOrig[i], j);
                auto ser = std::make_shared<S::SerializerH5>(writeMpi);
                ser->OpenFile(fname, false);
                pair.WriteSerialize(ser, "data", writeOrig, false, false);
                ser->CloseFile();
            }
            MPI_Comm_free(&writeComm);
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // --- Read phase: all ranks with even-split ---
    {
        auto [startRow, endRow] = EvenSplitRange(worldMpi.rank, worldMpi.size, nGlobalWrite);
        DNDS::index nLocal = endRow - startRow;

        std::vector<DNDS::index> readOrig(nLocal);
        for (DNDS::index i = 0; i < nLocal; i++)
            readOrig[i] = startRow + i;

        if constexpr (std::is_same_v<L, LayoutStaticFixed>)
        {
            using TArray = ParArray<T, RS>;
            using TPair = ArrayPair<TArray>;
            TPair pair;
            pair.InitPair("rdNp::rPair", worldMpi);
            pair.father->Resize(nLocal);
            pair.son->Resize(0);
            auto ser = std::make_shared<S::SerializerH5>(worldMpi);
            ser->OpenFile(fname, true);
            pair.ReadSerializeRedistributed(ser, "data", readOrig);
            ser->CloseFile();
            for (DNDS::index i = 0; i < nLocal; i++)
                for (DNDS::rowsize j = 0; j < RS; j++)
                    CHECK(pair.father->operator()(i, j) == MakeTestValue<T>(readOrig[i], j));
        }
        else if constexpr (std::is_same_v<L, LayoutDynamic>)
        {
            using TArray = ParArray<T, DynamicSize>;
            using TPair = ArrayPair<TArray>;
            TPair pair;
            pair.InitPair("rdNp::rPair", worldMpi);
            pair.father->Resize(nLocal, RS);
            pair.son->Resize(0, RS);
            auto ser = std::make_shared<S::SerializerH5>(worldMpi);
            ser->OpenFile(fname, true);
            pair.ReadSerializeRedistributed(ser, "data", readOrig);
            ser->CloseFile();
            for (DNDS::index i = 0; i < nLocal; i++)
                for (DNDS::rowsize j = 0; j < RS; j++)
                    CHECK(pair.father->operator()(i, j) == MakeTestValue<T>(readOrig[i], j));
        }
        else // CSR
        {
            using TArray = ParArray<T, NonUniformSize>;
            using TPair = ArrayPair<TArray>;
            TPair pair;
            pair.InitPair("rdNp::rPair", worldMpi);
            pair.father->Resize(nLocal);
            pair.son->Resize(0);
            auto ser = std::make_shared<S::SerializerH5>(worldMpi);
            ser->OpenFile(fname, true);
            pair.ReadSerializeRedistributed(ser, "data", readOrig);
            ser->CloseFile();
            for (DNDS::index i = 0; i < nLocal; i++)
            {
                CHECK(pair.father->RowSize(i) == csrRowSize(readOrig[i]));
                for (DNDS::rowsize j = 0; j < csrRowSize(readOrig[i]); j++)
                    CHECK(pair.father->operator()(i, j) == MakeTestValue<T>(readOrig[i], j));
            }
        }
    }
}

TEST_CASE_TEMPLATE("redistribute different-np", Tag, REDIST_ALL_TAGS)
{
    using T = typename Tag::type;
    using L = typename Tag::layout;
    constexpr DNDS::rowsize RS = Tag::rs;

    MPIInfo mpi(MPI_COMM_WORLD);
    if (mpi.size < 4)
        return;

    for (int npWrite : {1, 2, 3})
    {
        for (DNDS::index baseSize : {5, 30, 537})
        {
            CAPTURE(npWrite);
            CAPTURE(baseSize);
            TestDifferentNp<T, L, RS>(npWrite, baseSize);
        }
    }
}

// ===================================================================
// SerializerJSON — vector round-trip
// ===================================================================
TEST_CASE("SerializerJSON vector round-trip" * doctest::test_suite("rank-local"))
{
    std::string fname = TmpJSON("vec");
    FileGuard guard(fname);

    const std::vector<real> wReals = {1.1, 2.2, 3.3, 4.4, 5.5};
    const std::vector<DNDS::index> wIndices = {10, 20, 30};
    const std::vector<rowsize> wRows = {1, 2, 3, 4};

    // --- Write ---
    {
        S::SerializerJSON ser;
        ser.OpenFile(fname, false);
        ser.CreatePath("/vectors");
        ser.GoToPath("/vectors");

        ser.WriteRealVector("reals", wReals, S::ArrayGlobalOffset_Unknown);
        ser.WriteIndexVector("indices", wIndices, S::ArrayGlobalOffset_Unknown);
        ser.WriteRowsizeVector("rows", wRows, S::ArrayGlobalOffset_Unknown);

        ser.CloseFile();
    }

    // --- Read ---
    {
        S::SerializerJSON ser;
        ser.OpenFile(fname, true);
        ser.GoToPath("/vectors");

        std::vector<real> rReals;
        std::vector<DNDS::index> rIndices;
        std::vector<rowsize> rRows;
        S::ArrayGlobalOffset off = S::ArrayGlobalOffset_Unknown;

        ser.ReadRealVector("reals", rReals, off);
        off = S::ArrayGlobalOffset_Unknown;
        ser.ReadIndexVector("indices", rIndices, off);
        off = S::ArrayGlobalOffset_Unknown;
        ser.ReadRowsizeVector("rows", rRows, off);

        REQUIRE(rReals.size() == wReals.size());
        for (size_t i = 0; i < wReals.size(); ++i)
            CHECK(rReals[i] == doctest::Approx(wReals[i]));

        REQUIRE(rIndices.size() == wIndices.size());
        for (size_t i = 0; i < wIndices.size(); ++i)
            CHECK(rIndices[i] == wIndices[i]);

        REQUIRE(rRows.size() == wRows.size());
        for (size_t i = 0; i < wRows.size(); ++i)
            CHECK(rRows[i] == wRows[i]);

        ser.CloseFile();
    }
}

// ===================================================================
// SerializerJSON — uint8 array round-trip (with and without codec)
// ===================================================================
TEST_CASE("SerializerJSON uint8 array round-trip" * doctest::test_suite("rank-local"))
{
    // Prepare a known byte pattern 0..255 repeated to 512 bytes.
    std::vector<uint8_t> pattern(512);
    for (size_t i = 0; i < pattern.size(); ++i)
        pattern[i] = static_cast<uint8_t>(i & 0xFF);

    SUBCASE("without codec")
    {
        std::string fname = TmpJSON("u8_raw");
        FileGuard guard(fname);

        {
            S::SerializerJSON ser;
            ser.SetUseCodecOnUint8(false);
            ser.OpenFile(fname, false);
            ser.CreatePath("/data");
            ser.GoToPath("/data");
            ser.WriteUint8Array("bytes", pattern.data(),
                                static_cast<DNDS::index>(pattern.size()),
                                S::ArrayGlobalOffset_Unknown);
            ser.CloseFile();
        }

        {
            S::SerializerJSON ser;
            ser.OpenFile(fname, true);
            ser.GoToPath("/data");

            DNDS::index sz = 0;
            S::ArrayGlobalOffset off = S::ArrayGlobalOffset_Unknown;
            // First call: get size only (nullptr)
            ser.ReadUint8Array("bytes", nullptr, sz, off);
            REQUIRE(sz == static_cast<DNDS::index>(pattern.size()));

            std::vector<uint8_t> readBack(sz);
            off = S::ArrayGlobalOffset_Unknown;
            ser.ReadUint8Array("bytes", readBack.data(), sz, off);
            CHECK(readBack == pattern);

            ser.CloseFile();
        }
    }

    SUBCASE("with codec (base64 + zlib)")
    {
        std::string fname = TmpJSON("u8_codec");
        FileGuard guard(fname);

        {
            S::SerializerJSON ser;
            ser.SetUseCodecOnUint8(true);
            ser.SetDeflateLevel(5);
            ser.OpenFile(fname, false);
            ser.CreatePath("/data");
            ser.GoToPath("/data");
            ser.WriteUint8Array("bytes", pattern.data(),
                                static_cast<DNDS::index>(pattern.size()),
                                S::ArrayGlobalOffset_Unknown);
            ser.CloseFile();
        }

        {
            S::SerializerJSON ser;
            ser.OpenFile(fname, true);
            ser.GoToPath("/data");

            DNDS::index sz = 0;
            S::ArrayGlobalOffset off = S::ArrayGlobalOffset_Unknown;
            ser.ReadUint8Array("bytes", nullptr, sz, off);
            REQUIRE(sz == static_cast<DNDS::index>(pattern.size()));

            std::vector<uint8_t> readBack(sz);
            off = S::ArrayGlobalOffset_Unknown;
            ser.ReadUint8Array("bytes", readBack.data(), sz, off);
            CHECK(readBack == pattern);

            ser.CloseFile();
        }
    }
}

// ===================================================================
// SerializerJSON — path operations
// ===================================================================
TEST_CASE("SerializerJSON path operations" * doctest::test_suite("rank-local"))
{
    std::string fname = TmpJSON("paths");
    FileGuard guard(fname);

    S::SerializerJSON ser;
    ser.OpenFile(fname, false);

    // Create nested hierarchy
    ser.CreatePath("/a");
    ser.GoToPath("/a");
    ser.CreatePath("b");
    ser.GoToPath("b");
    ser.CreatePath("c");
    ser.CreatePath("d");

    // Current path should be /a/b
    CHECK(ser.GetCurrentPath() == "/a/b");

    // Listing /a/b should contain "c" and "d"
    auto entries = ser.ListCurrentPath();
    CHECK(entries.count("c") == 1);
    CHECK(entries.count("d") == 1);

    // Go to /a/b/c and write something to verify it's valid
    ser.GoToPath("c");
    CHECK(ser.GetCurrentPath() == "/a/b/c");
    ser.WriteInt("val", 99);

    ser.CloseFile();

    // Verify the written value survived
    {
        S::SerializerJSON reader;
        reader.OpenFile(fname, true);
        reader.GoToPath("/a/b/c");
        int v = 0;
        reader.ReadInt("val", v);
        CHECK(v == 99);
        reader.CloseFile();
    }
}

// ===================================================================
// SerializerJSON — shared pointer deduplication
// ===================================================================
TEST_CASE("SerializerJSON shared pointer deduplication" * doctest::test_suite("rank-local"))
{
    std::string fname = TmpJSON("shared");
    FileGuard guard(fname);

    // Build a shared index vector
    auto sharedVec = std::make_shared<host_device_vector<DNDS::index>>();
    sharedVec->resize(5);
    for (size_t i = 0; i < 5; ++i)
        (*sharedVec)[i] = static_cast<DNDS::index>(100 + i);

    // --- Write: same shared_ptr under two names ---
    {
        S::SerializerJSON ser;
        ser.OpenFile(fname, false);
        ser.CreatePath("/dedup");
        ser.GoToPath("/dedup");

        ser.WriteSharedIndexVector("first", sharedVec, S::ArrayGlobalOffset_Unknown);
        ser.WriteSharedIndexVector("second", sharedVec, S::ArrayGlobalOffset_Unknown);

        ser.CloseFile();
    }

    // --- Read back both ---
    {
        S::SerializerJSON ser;
        ser.OpenFile(fname, true);
        ser.GoToPath("/dedup");

        DNDS::ssp<host_device_vector<DNDS::index>> readFirst;
        DNDS::ssp<host_device_vector<DNDS::index>> readSecond;
        S::ArrayGlobalOffset off = S::ArrayGlobalOffset_Unknown;

        ser.ReadSharedIndexVector("first", readFirst, off);
        off = S::ArrayGlobalOffset_Unknown;
        ser.ReadSharedIndexVector("second", readSecond, off);

        REQUIRE(readFirst);
        REQUIRE(readSecond);

        // Both should resolve to the same underlying data (deduplication)
        CHECK(readFirst.get() == readSecond.get());

        // Values should match
        REQUIRE(readFirst->size() == 5);
        for (size_t i = 0; i < 5; ++i)
            CHECK((*readFirst)[i] == static_cast<DNDS::index>(100 + i));

        ser.CloseFile();
    }
}

// ===================================================================
// SerializerH5 — scalar round-trip
// ===================================================================
TEST_CASE("SerializerH5 scalar round-trip")
{
    MPIInfo mpi(MPI_COMM_WORLD);
    std::string fname = TmpH5("h5scalar");
    FileGuard guard(fname, true);

    // --- Write ---
    {
        S::SerializerH5 ser(mpi);
        ser.OpenFile(fname, false);
        ser.CreatePath("/scalars");
        ser.GoToPath("/scalars");

        ser.WriteInt("myInt", 42);
        ser.WriteIndex("myIdx", 987654321LL);
        ser.WriteReal("myReal", 2.718281828);
        ser.WriteString("myStr", "world");

        ser.CloseFile();
    }

    MPI_Barrier(MPI_COMM_WORLD);

    // --- Read ---
    {
        S::SerializerH5 ser(mpi);
        ser.OpenFile(fname, true);
        ser.GoToPath("/scalars");

        int rInt = 0;
        DNDS::index rIdx = 0;
        real rReal = 0.0;
        std::string rStr;

        ser.ReadInt("myInt", rInt);
        ser.ReadIndex("myIdx", rIdx);
        ser.ReadReal("myReal", rReal);
        ser.ReadString("myStr", rStr);

        CHECK(rInt == 42);
        CHECK(rIdx == 987654321LL);
        CHECK(rReal == doctest::Approx(2.718281828));
        CHECK(rStr == "world");

        ser.CloseFile();
    }
}

// ===================================================================
// SerializerH5 — vector round-trip (each rank writes its own portion)
// ===================================================================
TEST_CASE("SerializerH5 vector round-trip")
{
    MPIInfo mpi(MPI_COMM_WORLD);
    std::string fname = TmpH5("h5vec");
    FileGuard guard(fname, true);

    const DNDS::index N = 10; // elements per rank
    DNDS::index globalSize = static_cast<DNDS::index>(mpi.size) * N;
    DNDS::index myOffset = static_cast<DNDS::index>(mpi.rank) * N;

    // Build local data
    std::vector<real> wReals(N);
    std::vector<DNDS::index> wIndices(N);
    for (DNDS::index i = 0; i < N; ++i)
    {
        wReals[i] = static_cast<real>(myOffset + i) * 0.1;
        wIndices[i] = myOffset + i;
    }

    S::ArrayGlobalOffset distOff(globalSize, myOffset);

    // --- Write ---
    {
        S::SerializerH5 ser(mpi);
        ser.OpenFile(fname, false);
        ser.CreatePath("/vecs");
        ser.GoToPath("/vecs");

        ser.WriteRealVector("reals", wReals, distOff);
        ser.WriteIndexVector("indices", wIndices, distOff);

        ser.CloseFile();
    }

    MPI_Barrier(MPI_COMM_WORLD);

    // --- Read (always use ArrayGlobalOffset_Unknown; H5 auto-detects from ::rank_offsets) ---
    {
        S::SerializerH5 ser(mpi);
        ser.OpenFile(fname, true);
        ser.GoToPath("/vecs");

        std::vector<real> rReals;
        std::vector<DNDS::index> rIndices;
        S::ArrayGlobalOffset offR = S::ArrayGlobalOffset_Unknown;
        S::ArrayGlobalOffset offI = S::ArrayGlobalOffset_Unknown;

        ser.ReadRealVector("reals", rReals, offR);
        ser.ReadIndexVector("indices", rIndices, offI);

        REQUIRE(rReals.size() == static_cast<size_t>(N));
        for (DNDS::index i = 0; i < N; ++i)
            CHECK(rReals[i] == doctest::Approx(wReals[i]));

        REQUIRE(rIndices.size() == static_cast<size_t>(N));
        for (DNDS::index i = 0; i < N; ++i)
            CHECK(rIndices[i] == wIndices[i]);

        ser.CloseFile();
    }
}

// ===================================================================
// SerializerH5 — distributed vector (unknown offset on read)
// ===================================================================
TEST_CASE("SerializerH5 distributed vector")
{
    MPIInfo mpi(MPI_COMM_WORLD);
    std::string fname = TmpH5("h5dist");
    FileGuard guard(fname, true);

    // Each rank writes a variable-size portion.
    // Rank r writes (r + 1) * 3 elements.
    const DNDS::index localN = static_cast<DNDS::index>(mpi.rank + 1) * 3;

    // Compute global size and per-rank offset via MPI scan.
    DNDS::index localN64 = localN;
    DNDS::index myOffset = 0;
    MPI_Scan(&localN64, &myOffset, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
    myOffset -= localN64; // exclusive prefix sum
    DNDS::index globalSize = 0;
    MPI_Allreduce(&localN64, &globalSize, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);

    S::ArrayGlobalOffset distOff(globalSize, myOffset);

    // Fill local data: each element is (globalIndex * 7 + 3)
    std::vector<DNDS::index> wData(localN);
    for (DNDS::index i = 0; i < localN; ++i)
        wData[i] = (myOffset + i) * 7 + 3;

    // --- Write ---
    {
        S::SerializerH5 ser(mpi);
        ser.OpenFile(fname, false);
        ser.CreatePath("/dist");
        ser.GoToPath("/dist");

        ser.WriteIndexVector("data", wData, distOff);

        ser.CloseFile();
    }

    MPI_Barrier(MPI_COMM_WORLD);

    // --- Read with Unknown offset (auto-detect from rank_offsets) ---
    {
        S::SerializerH5 ser(mpi);
        ser.OpenFile(fname, true);
        ser.GoToPath("/dist");

        std::vector<DNDS::index> rData;
        S::ArrayGlobalOffset offR = S::ArrayGlobalOffset_Unknown;

        ser.ReadIndexVector("data", rData, offR);

        REQUIRE(rData.size() == static_cast<size_t>(localN));
        for (DNDS::index i = 0; i < localN; ++i)
            CHECK(rData[i] == (myOffset + i) * 7 + 3);

        ser.CloseFile();
    }

    // --- Read with explicit known offset (pre-allocate the vector) ---
    {
        S::SerializerH5 ser(mpi);
        ser.OpenFile(fname, true);
        ser.GoToPath("/dist");

        std::vector<DNDS::index> rData(static_cast<size_t>(localN), 0);
        S::ArrayGlobalOffset offR(localN, myOffset);

        ser.ReadIndexVector("data", rData, offR);

        REQUIRE(rData.size() == static_cast<size_t>(localN));
        for (DNDS::index i = 0; i < localN; ++i)
            CHECK(rData[i] == (myOffset + i) * 7 + 3);

        ser.CloseFile();
    }
}

// ===================================================================
// SerializerH5 — uint8 distributed round-trip
// ===================================================================
TEST_CASE("SerializerH5 uint8 distributed round-trip")
{
    MPIInfo mpi(MPI_COMM_WORLD);
    std::string fname = TmpH5("h5u8");
    FileGuard guard(fname, true);

    const DNDS::index localN = 64;
    DNDS::index globalSize = static_cast<DNDS::index>(mpi.size) * localN;
    DNDS::index myOffset = static_cast<DNDS::index>(mpi.rank) * localN;

    S::ArrayGlobalOffset distOff(globalSize, myOffset);

    // Fill local bytes: cyclic pattern seeded by rank
    std::vector<uint8_t> wBytes(localN);
    for (DNDS::index i = 0; i < localN; ++i)
        wBytes[i] = static_cast<uint8_t>((myOffset + i) & 0xFF);

    // --- Write ---
    {
        S::SerializerH5 ser(mpi);
        ser.OpenFile(fname, false);
        ser.CreatePath("/bytes");
        ser.GoToPath("/bytes");

        ser.WriteUint8Array("raw", wBytes.data(), localN, distOff);

        ser.CloseFile();
    }

    MPI_Barrier(MPI_COMM_WORLD);

    // --- Read (two-pass: nullptr to query size, then actual read with same offset) ---
    {
        S::SerializerH5 ser(mpi);
        ser.OpenFile(fname, true);
        ser.GoToPath("/bytes");

        // Pass 1: query size (data=nullptr)
        DNDS::index sz = 0;
        S::ArrayGlobalOffset offR = S::ArrayGlobalOffset_Unknown;
        ser.ReadUint8Array("raw", nullptr, sz, offR);
        REQUIRE(sz == localN);

        // Pass 2: actual read (reuse offR from pass 1, do NOT reset to Unknown)
        std::vector<uint8_t> rBytes(sz);
        ser.ReadUint8Array("raw", rBytes.data(), sz, offR);

        REQUIRE(rBytes.size() == static_cast<size_t>(localN));
        CHECK(rBytes == wBytes);

        ser.CloseFile();
    }
}

// ===================================================================
// SerializerH5 — Bitshuffle LZ4 and path operations
// ===================================================================
TEST_CASE("SerializerH5 round-trips Bitshuffle LZ4 typed and raw arrays")
{
    const MPIInfo mpi(MPI_COMM_WORLD);
    int available = S::HDF5Compression::CanEncode(S::HDF5Compression::bitshuffleFilter);
    MPI_Allreduce(MPI_IN_PLACE, &available, 1, MPI_INT, MPI_MIN, mpi.comm);
    if (!available)
        return;

    const auto path = TmpH5("h5bitshuffle");
    FileGuard guard(path, true);
    constexpr DNDS::index entries = 4096;
    const int emptyRanks = mpi.size > 1 ? 1 : 0;
    const size_t count = mpi.rank < emptyRanks ? 0 : entries;
    std::vector<real> values(entries);
    std::vector<uint8_t> bytes(count);
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = mpi.rank + real(i / 17);
    for (size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = uint8_t(mpi.rank + ((i / 8) % 32));
    const std::vector<S::ByteMemorySegment> segments = bytes.empty()
                                                           ? std::vector<S::ByteMemorySegment>{}
                                                           : std::vector<S::ByteMemorySegment>{{0, DNDS::index(bytes.size())}};
    {
        S::SerializerH5 ser(mpi);
        ser.SetChunkAndCompression(256, {0, true});
        ser.OpenFile(path, false);
        ser.WriteRealVector("values", values, S::ArrayGlobalOffset_Parts);
        ser.WriteByteSegments("payload", bytes.data(), bytes.size(), segments, S::ArrayGlobalOffset_Parts);
        ser.CloseFile();
    }
    {
        S::SerializerH5 ser(mpi);
        ser.OpenFile(path, true);
        auto offset = S::ArrayGlobalOffset_Unknown;
        std::vector<real> actual;
        ser.ReadRealVector("values", actual, offset);
        CHECK(actual == values);
        auto byteOffset = S::ArrayGlobalOffset(DNDS::index(count), entries * std::max(0, mpi.rank - emptyRanks));
        std::vector<uint8_t> raw(bytes.size());
        ser.ReadByteSegments("payload", raw.data(), raw.size(), segments, byteOffset);
        CHECK(raw == bytes);
        ser.CloseFile();
    }
}

TEST_CASE("SerializerH5 path operations")
{
    MPIInfo mpi(MPI_COMM_WORLD);
    std::string fname = TmpH5("h5paths");
    FileGuard guard(fname, true);

    {
        S::SerializerH5 ser(mpi);
        ser.OpenFile(fname, false);

        ser.CreatePath("/x");
        ser.GoToPath("/x");

        CHECK(ser.GetCurrentPath() == "/x");

        ser.WriteInt("val", 7);

        // Groups in HDF5 are lazily created when content is written into them.
        // Navigate into each child and write a marker to materialize the group.
        auto cwd = ser.GetCurrentPath();
        ser.GoToPath("y");
        ser.WriteInt("marker", 1);
        ser.GoToPath(cwd);
        ser.GoToPath("z");
        ser.WriteInt("marker", 2);
        ser.GoToPath(cwd);

        ser.CloseFile();
    }

    MPI_Barrier(MPI_COMM_WORLD);

    {
        S::SerializerH5 ser(mpi);
        ser.OpenFile(fname, true);
        ser.GoToPath("/x");

        auto entries = ser.ListCurrentPath();
        CHECK(entries.count("y") == 1);
        CHECK(entries.count("z") == 1);

        int v = 0;
        ser.ReadInt("val", v);
        CHECK(v == 7);

        ser.CloseFile();
    }
}

// ===================================================================
// SerializerH5 — string round-trip
// ===================================================================
TEST_CASE("SerializerH5 string round-trip")
{
    MPIInfo mpi(MPI_COMM_WORLD);
    std::string fname = TmpH5("h5str");
    FileGuard guard(fname, true);

    {
        S::SerializerH5 ser(mpi);
        ser.OpenFile(fname, false);
        ser.CreatePath("/meta");
        ser.CreatePath("/empty_group");
        ser.GoToPath("/meta");
        ser.WriteString("solver", "euler3D");
        ser.WriteString("version", "1.2.3");
        ser.WriteString("empty", "");
        ser.CloseFile();
    }

    MPI_Barrier(MPI_COMM_WORLD);

    {
        S::SerializerH5 ser(mpi);
        ser.OpenFile(fname, true);
        ser.GoToPath("/empty_group");
        ser.GoToPath("/meta");

        std::string solver, version, empty = "sentinel";
        ser.ReadString("solver", solver);
        ser.ReadString("version", version);
        ser.ReadString("empty", empty);

        CHECK(solver == "euler3D");
        CHECK(version == "1.2.3");
        CHECK(empty.empty());

        ser.CloseFile();
    }
}
