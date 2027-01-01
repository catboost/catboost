#include "models_archive_reader.h"

#include <util/generic/hash_set.h>

namespace NModelsArchive {
    THashSet<TString> FilterKeys(const IModelsArchiveReader& reader, TStringBuf prefix, TStringBuf suffix) {
        THashSet<TString> result;
        const size_t count = reader.Count();
        for (size_t ind = 0; ind < count; ++ind) {
            TString path = reader.KeyByIndex(ind);
            if (path.StartsWith(prefix) && path.EndsWith(suffix)) {
                result.insert(std::move(path));
            }
        }
        return result;
    }
} //namespace NModelsArchive
