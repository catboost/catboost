#pragma once

#include <library/cpp/json/common/defs.h>
#include <library/cpp/containers/ordered_map/ordered_map.h>
#include <library/cpp/json/writer/json_value.h>

#include <util/generic/string.h>
#include <util/generic/hash.h>
#include <util/generic/vector.h>
#include <util/generic/deque.h>
#include <util/generic/utility.h>
#include <util/generic/yexception.h>
#include <util/system/compiler.h>
#include <util/system/yassert.h>

#include <utility>

namespace NJson::NOrderedJson {
    enum EJsonValueType {
        JSON_UNDEFINED /* "Undefined" */,
        JSON_NULL /* "Null" */,
        JSON_BOOLEAN /* "Boolean" */,
        JSON_INTEGER /* "Integer" */,
        JSON_DOUBLE /* "Double" */,
        JSON_STRING /* "String" */,
        JSON_MAP /* "Map" */,
        JSON_ARRAY /* "Array" */,
        JSON_UINTEGER /* "UInteger" */
    };

    class TJsonValue;

    class IScanCallback {
    public:
        virtual ~IScanCallback() = default;

        virtual bool Do(const TString& path, TJsonValue* parent, TJsonValue& value) = 0;
    };

    class TJsonValue {
        void Clear() noexcept;

    public:
        typedef NOrderedMap::TOrderedMap<TString, TJsonValue> TMapType;
        typedef TDeque<TJsonValue> TArray;

        TJsonValue() noexcept = default;
        TJsonValue(EJsonValueType type);
        TJsonValue(bool value) noexcept;
        TJsonValue(int value) noexcept;
        TJsonValue(unsigned int value) noexcept;
        TJsonValue(long value) noexcept;
        TJsonValue(unsigned long value) noexcept;
        TJsonValue(long long value) noexcept;
        TJsonValue(unsigned long long value) noexcept;
        TJsonValue(double value) noexcept;
        TJsonValue(TString value);
        TJsonValue(const char* value);
        template <class T>
        TJsonValue(const T*) = delete;
        TJsonValue(TStringBuf value);

        TJsonValue(const std::string& s)
            : TJsonValue(TStringBuf(s))
        {
        }

        TJsonValue(const TJsonValue& vval);
        TJsonValue(TJsonValue&& vval) noexcept;

        explicit TJsonValue(const NJson::TJsonValue& vval);

        TJsonValue& operator=(const TJsonValue& val) Y_LIFETIME_BOUND;
        TJsonValue& operator=(TJsonValue&& val) noexcept Y_LIFETIME_BOUND;

        ~TJsonValue() {
            Clear();
        }

        EJsonValueType GetType() const noexcept;
        TJsonValue& SetType(EJsonValueType type) Y_LIFETIME_BOUND;

        struct TUndefined {};

        // Dispatch just this node, without numeric coercion or traversal. Strings and
        // containers are borrowed from *this and are invalidated by mutation.
        template <class TVisitor>
        decltype(auto) Visit(TVisitor&& visitor) const & {
            switch (Type) {
                case JSON_UNDEFINED: return std::forward<TVisitor>(visitor)(TUndefined{});
                case JSON_NULL: return std::forward<TVisitor>(visitor)(nullptr);
                case JSON_BOOLEAN: return std::forward<TVisitor>(visitor)(Value.Boolean);
                case JSON_INTEGER: return std::forward<TVisitor>(visitor)(Value.Integer);
                case JSON_UINTEGER: return std::forward<TVisitor>(visitor)(Value.UInteger);
                case JSON_DOUBLE: return std::forward<TVisitor>(visitor)(Value.Double);
                case JSON_STRING: return std::forward<TVisitor>(visitor)(Value.String);
                case JSON_MAP: return std::forward<TVisitor>(visitor)(std::as_const(*Value.Map));
                case JSON_ARRAY: return std::forward<TVisitor>(visitor)(std::as_const(*Value.Array));
            }
            Y_UNREACHABLE();
        }

        TJsonValue& SetValue(const TJsonValue& value) Y_LIFETIME_BOUND;
        TJsonValue& SetValue(TJsonValue&& value) Y_LIFETIME_BOUND;

        // for Map
        TJsonValue& InsertValue(const TString& key, const TJsonValue& value) Y_LIFETIME_BOUND;
        TJsonValue& InsertValue(TStringBuf key, const TJsonValue& value) Y_LIFETIME_BOUND;
        TJsonValue& InsertValue(const char* key, const TJsonValue& value) Y_LIFETIME_BOUND;
        TJsonValue& InsertValue(const TString& key, TJsonValue&& value) Y_LIFETIME_BOUND;
        TJsonValue& InsertValue(TStringBuf key, TJsonValue&& value) Y_LIFETIME_BOUND;
        TJsonValue& InsertValue(const char* key, TJsonValue&& value) Y_LIFETIME_BOUND;

        // for Array
        TJsonValue& AppendValue(const TJsonValue& value) Y_LIFETIME_BOUND;
        TJsonValue& AppendValue(TJsonValue&& value) Y_LIFETIME_BOUND;
        TJsonValue& Back() Y_LIFETIME_BOUND;
        const TJsonValue& Back() const Y_LIFETIME_BOUND;

        // path lookup syntax
        //  1. steps delimited by delimiter char
        //  2. if step is use square brackets `[1]` - array lookup by index will be performed
        //    2.1 negative `[-1]` indexes allow to lookup array-items from end
        //    2.2 empty brackets `[]` in modification methods allow to create an item
        //  3. otherwise - dict lookup by string-key will be performed
        bool GetValueByPath(TStringBuf path, TJsonValue& result, char delimiter = '.') const;
        bool SetValueByPath(TStringBuf path, const TJsonValue& value, char delimiter = '.');
        bool SetValueByPath(TStringBuf path, TJsonValue&& value, char delimiter = '.');

        // returns NULL on failure
        const TJsonValue* GetValueByPath(TStringBuf path, char delimiter = '.') const noexcept Y_LIFETIME_BOUND;
        TJsonValue* GetValueByPath(TStringBuf path, char delimiter = '.') noexcept Y_LIFETIME_BOUND;

        void EraseValue(TStringBuf key);
        void EraseValue(size_t index);

        TJsonValue& operator[](size_t idx) Y_LIFETIME_BOUND;
        TJsonValue& operator[](const TStringBuf& key) Y_LIFETIME_BOUND;
        const TJsonValue& operator[](size_t idx) const noexcept Y_LIFETIME_BOUND;
        const TJsonValue& operator[](const TStringBuf& key) const noexcept Y_LIFETIME_BOUND;

        bool GetBoolean() const;
        long long GetInteger() const;
        unsigned long long GetUInteger() const;
        double GetDouble() const;
        const TString& GetString() const Y_LIFETIME_BOUND;
        const TMapType& GetMap() const Y_LIFETIME_BOUND;
        const TArray& GetArray() const Y_LIFETIME_BOUND;

        // throwing TJsonException possible
        bool GetBooleanSafe() const;
        long long GetIntegerSafe() const;
        unsigned long long GetUIntegerSafe() const;
        double GetDoubleSafe() const;
        const TString& GetStringSafe() const Y_LIFETIME_BOUND;
        const TMapType& GetMapSafe() const Y_LIFETIME_BOUND;
        TMapType& GetMapSafe() Y_LIFETIME_BOUND;
        const TArray& GetArraySafe() const Y_LIFETIME_BOUND;
        TArray& GetArraySafe() Y_LIFETIME_BOUND;

        bool GetBooleanSafe(bool defaultValue) const;
        long long GetIntegerSafe(long long defaultValue) const;
        unsigned long long GetUIntegerSafe(unsigned long long defaultValue) const;
        double GetDoubleSafe(double defaultValue) const;
        TString GetStringSafe(const TString& defaultValue) const;

        bool GetBooleanRobust() const noexcept;
        long long GetIntegerRobust() const noexcept;
        unsigned long long GetUIntegerRobust() const noexcept;
        double GetDoubleRobust() const noexcept;
        TString GetStringRobust() const;
        NJson::TJsonValue GetNonOrderedJsonValue() const;

        // Exception-free accessors
        bool GetBoolean(bool* value) const noexcept;
        bool GetInteger(long long* value) const noexcept;
        bool GetUInteger(unsigned long long* value) const noexcept;
        bool GetDouble(double* value) const noexcept;
        bool GetMapPointer(const TMapType** value) const noexcept;
        bool GetArrayPointer(const TArray** value) const noexcept;

        bool GetString(TString* value) const;
        bool GetMap(TMapType* value) const;
        bool GetArray(TArray* value) const;
        bool GetValue(size_t index, TJsonValue* value) const;
        bool GetValue(TStringBuf key, TJsonValue* value) const;
        bool GetValuePointer(size_t index, const TJsonValue** value) const noexcept;
        bool GetValuePointer(TStringBuf key, const TJsonValue** value) const noexcept;
        bool GetValuePointer(TStringBuf key, TJsonValue** value) noexcept;

        // Checking for defined non-null value
        bool IsDefined() const noexcept {
            return Type != JSON_UNDEFINED && Type != JSON_NULL;
        }

        bool IsNull() const noexcept;
        bool IsBoolean() const noexcept;
        bool IsDouble() const noexcept;
        bool IsString() const noexcept;
        bool IsMap() const noexcept;
        bool IsArray() const noexcept;

        /// @return true if JSON_INTEGER or (JSON_UINTEGER and Value <= Max<long long>)
        bool IsInteger() const noexcept;

        /// @return true if JSON_UINTEGER or (JSON_INTEGER and Value >= 0)
        bool IsUInteger() const noexcept;

        bool Has(const TStringBuf& key) const noexcept;
        bool Has(size_t key) const noexcept;

        void Scan(IScanCallback& callback);

        /// Non-robust comparison.
        bool operator==(const TJsonValue& rhs) const;

        void Swap(TJsonValue& rhs) noexcept;

        static const TJsonValue UNDEFINED;

        // save using util/ysaveload.h serialization (not to JSON stream)
        void Save(IOutputStream* s) const;
        // load using util/ysaveload.h serialization (not as JSON stream)
        void Load(IInputStream* s);

        NJson::TJsonValue MakeNonOrderedTJsonValue() const;

    private:
        EJsonValueType Type = JSON_UNDEFINED;
        union TValueUnion {
            bool Boolean;
            long long Integer;
            unsigned long long UInteger;
            double Double;
            TString String;
            TMapType* Map;
            TArray* Array;

            TValueUnion() noexcept {
                Zero(*this);
            }
            ~TValueUnion() noexcept {
            }
        };
        TValueUnion Value;
        void DoScan(const TString& path, TJsonValue* parent, IScanCallback& callback);
        void SwapWithUndefined(TJsonValue& output) noexcept;

        /**
            @throw yexception if Back shouldn't be called on the object.
         */
        void BackChecks() const;
    };

    inline bool GetBoolean(const TJsonValue& jv, size_t index, bool* value) noexcept {
        return jv[index].GetBoolean(value);
    }

    inline bool GetInteger(const TJsonValue& jv, size_t index, long long* value) noexcept {
        return jv[index].GetInteger(value);
    }

    inline bool GetUInteger(const TJsonValue& jv, size_t index, unsigned long long* value) noexcept {
        return jv[index].GetUInteger(value);
    }

    inline bool GetDouble(const TJsonValue& jv, size_t index, double* value) noexcept {
        return jv[index].GetDouble(value);
    }

    inline bool GetString(const TJsonValue& jv, size_t index, TString* value) {
        return jv[index].GetString(value);
    }

    bool GetMapPointer(const TJsonValue& jv, size_t index, const TJsonValue::TMapType** value);
    bool GetArrayPointer(const TJsonValue& jv, size_t index, const TJsonValue::TArray** value);

    inline bool GetBoolean(const TJsonValue& jv, TStringBuf key, bool* value) noexcept {
        return jv[key].GetBoolean(value);
    }

    inline bool GetInteger(const TJsonValue& jv, TStringBuf key, long long* value) noexcept {
        return jv[key].GetInteger(value);
    }

    inline bool GetUInteger(const TJsonValue& jv, TStringBuf key, unsigned long long* value) noexcept {
        return jv[key].GetUInteger(value);
    }

    inline bool GetDouble(const TJsonValue& jv, TStringBuf key, double* value) noexcept {
        return jv[key].GetDouble(value);
    }

    inline bool GetString(const TJsonValue& jv, TStringBuf key, TString* value) {
        return jv[key].GetString(value);
    }

    bool GetMapPointer(const TJsonValue& jv, const TStringBuf key, const TJsonValue::TMapType** value);
    bool GetArrayPointer(const TJsonValue& jv, const TStringBuf key, const TJsonValue::TArray** value);

    class TJsonMap: public TJsonValue {
    public:
        TJsonMap()
            : TJsonValue(NJson::NOrderedJson::JSON_MAP)
        {
        }

        TJsonMap(const std::initializer_list<std::pair<TString, TJsonValue>>& list)
            : TJsonValue(NJson::NOrderedJson::JSON_MAP)
        {
            GetMapSafe() = [&list]() {
                TJsonValue::TMapType map;
                for (const auto& [key, value] : list) {
                    map[key] = value;
                }
                return map;
            }();
        }
    };

    class TJsonArray: public TJsonValue {
    public:
        TJsonArray()
            : TJsonValue(NJson::NOrderedJson::JSON_ARRAY)
        {
        }

        TJsonArray(const std::initializer_list<TJsonValue>& list)
            : TJsonValue(NJson::NOrderedJson::JSON_ARRAY)
        {
            GetArraySafe() = TJsonValue::TArray(list);
        }
    };
} // namespace NJson::NOrderedJson
