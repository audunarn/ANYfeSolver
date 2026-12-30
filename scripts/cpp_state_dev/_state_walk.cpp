// Development-only canonical-tree kernel for the S3 / S3 V2D state modules.
//
// canonical_tree(value) walks `value` and returns either
//   * a freshly owned tree of exact dict / list / str / bool / int / float /
//     None equal to what the Python `_canonical_value` returns, or
//   * NotImplemented, meaning "this kernel does not decide; replay the whole
//     value in Python".  Nothing was observed or mutated by the refusal.
// Real internal failures (MemoryError, ...) are raised, never converted.
//
// Accepted: exact dict with exact str keys, exact list/tuple, exact
// str/bool/int/float/None, and exact numpy.ndarray whose dtype object *is*
// the native float64 or native int64 dtype (strided, Fortran and 0-d included;
// int32, byte-swapped and every other dtype are refused).  Arrays are
// converted with ndarray.tolist() (no raw buffer access) and the resulting
// plain lists are normalised like any other value.
// Refused: every other type (subclasses, Mapping/Sequence ducks, numpy
// scalars, other dtypes, bytes, ...), non-str keys, non-finite floats and
// nesting deeper than kMaxDepth (which also bounds cycles).  The kernel never
// calls a method on a refused or foreign object, so foreign code is only ever
// run by the single Python replay.
//
// Lifetime: each container is held with a strong reference while it is
// walked, list/tuple items are re-read by index with a fresh strong reference
// per step (an allocation may run a GC callback that mutates a list), and
// dicts are snapshotted with PyDict_Items before any allocation-heavy work.
// The GIL is never released and nothing is cached between calls except the
// numpy ndarray type and float64 dtype objects resolved at import.

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cmath>

#ifdef Py_GIL_DISABLED
#error "_state_walk requires a GIL build; free-threaded CPython is unsupported"
#endif

namespace {

constexpr int kMaxDepth = 100;

PyObject *g_ndarray_type = nullptr;
PyObject *g_float64_dtype = nullptr;
PyObject *g_int64_dtype = nullptr;
unsigned long long g_calls = 0;
unsigned long long g_native = 0;
unsigned long long g_refused = 0;

class Ref {
 public:
  explicit Ref(PyObject *p = nullptr) : p_(p) {}
  ~Ref() { Py_XDECREF(p_); }
  Ref(const Ref &) = delete;
  Ref &operator=(const Ref &) = delete;
  PyObject *get() const { return p_; }
  PyObject *release() {
    PyObject *p = p_;
    p_ = nullptr;
    return p;
  }

 private:
  PyObject *p_;
};

PyObject *refuse() { Py_RETURN_NOTIMPLEMENTED; }
bool is_refusal(PyObject *r) { return r == Py_NotImplemented; }

// Returns a new reference, NotImplemented (new reference), or nullptr+error.
PyObject *walk(PyObject *value, int depth);

PyObject *walk_sequence(PyObject *seq, bool is_list, int depth) {
  Ref hold(Py_NewRef(seq));
  Ref out(PyList_New(0));
  if (!out.get()) return nullptr;
  for (Py_ssize_t i = 0;; ++i) {
    const Py_ssize_t n = is_list ? PyList_GET_SIZE(seq) : PyTuple_GET_SIZE(seq);
    if (i >= n) break;
    Ref item(Py_NewRef(is_list ? PyList_GET_ITEM(seq, i)
                               : PyTuple_GET_ITEM(seq, i)));
    Ref made(walk(item.get(), depth + 1));
    if (!made.get()) return nullptr;
    if (is_refusal(made.get())) return made.release();
    if (PyList_Append(out.get(), made.get()) < 0) return nullptr;
  }
  return out.release();
}

PyObject *walk_dict(PyObject *dict, int depth) {
  Ref hold(Py_NewRef(dict));
  Ref items(PyDict_Items(dict));  // private snapshot holding strong refs
  if (!items.get()) return nullptr;
  Ref out(PyDict_New());
  if (!out.get()) return nullptr;
  const Py_ssize_t n = PyList_GET_SIZE(items.get());
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject *pair = PyList_GET_ITEM(items.get(), i);
    PyObject *key = PyTuple_GET_ITEM(pair, 0);
    PyObject *member = PyTuple_GET_ITEM(pair, 1);
    if (!PyUnicode_CheckExact(key)) return refuse();
    Ref made(walk(member, depth + 1));
    if (!made.get()) return nullptr;
    if (is_refusal(made.get())) return made.release();
    if (PyDict_SetItem(out.get(), key, made.get()) < 0) return nullptr;
  }
  return out.release();
}

PyObject *walk_array(PyObject *array, int depth) {
  Ref hold(Py_NewRef(array));
  Ref dtype(PyObject_GetAttrString(array, "dtype"));
  if (!dtype.get()) return nullptr;
  if (dtype.get() != g_float64_dtype && dtype.get() != g_int64_dtype) {
    return refuse();
  }
  Ref nested(PyObject_CallMethod(array, "tolist", nullptr));
  if (!nested.get()) return nullptr;
  return walk(nested.get(), depth + 1);
}

PyObject *walk(PyObject *value, int depth) {
  if (depth > kMaxDepth) return refuse();
  if (value == Py_None || value == Py_True || value == Py_False ||
      PyUnicode_CheckExact(value) || PyLong_CheckExact(value)) {
    return Py_NewRef(value);
  }
  if (PyFloat_CheckExact(value)) {
    const double d = PyFloat_AS_DOUBLE(value);
    if (!std::isfinite(d)) return refuse();
    if (d == 0.0) return PyFloat_FromDouble(0.0);  // also maps -0.0
    return Py_NewRef(value);
  }
  if (PyList_CheckExact(value)) return walk_sequence(value, true, depth);
  if (PyTuple_CheckExact(value)) return walk_sequence(value, false, depth);
  if (PyDict_CheckExact(value)) return walk_dict(value, depth);
  if (Py_TYPE(value) == reinterpret_cast<PyTypeObject *>(g_ndarray_type)) {
    return walk_array(value, depth);
  }
  return refuse();
}

PyObject *canonical_tree(PyObject *, PyObject *value) {
  ++g_calls;
  PyObject *result = walk(value, 0);
  if (!result) return nullptr;
  if (is_refusal(result)) {
    ++g_refused;
  } else {
    ++g_native;
  }
  return result;
}

PyObject *stats(PyObject *, PyObject *) {
  return Py_BuildValue("{s:K,s:K,s:K}", "calls", g_calls, "native", g_native,
                       "refused", g_refused);
}

PyObject *reset_stats(PyObject *, PyObject *) {
  g_calls = g_native = g_refused = 0;
  Py_RETURN_NONE;
}

PyMethodDef kMethods[] = {
    {"canonical_tree", canonical_tree, METH_O,
     "Owned canonical tree of an exact-builtin value, or NotImplemented."},
    {"stats", stats, METH_NOARGS, "Kernel call counters."},
    {"reset_stats", reset_stats, METH_NOARGS, "Zero the kernel counters."},
    {nullptr, nullptr, 0, nullptr}};

PyModuleDef kModule = {PyModuleDef_HEAD_INIT,
                       "_state_walk",
                       "Development-only canonical state tree kernel.",
                       -1,
                       kMethods,
                       nullptr,
                       nullptr,
                       nullptr,
                       nullptr};

}  // namespace

PyMODINIT_FUNC PyInit__state_walk(void) {
  Ref numpy(PyImport_ImportModule("numpy"));
  if (!numpy.get()) return nullptr;
  Ref ndarray(PyObject_GetAttrString(numpy.get(), "ndarray"));
  Ref dtype_type(PyObject_GetAttrString(numpy.get(), "dtype"));
  Ref float64(PyObject_GetAttrString(numpy.get(), "float64"));
  Ref int64(PyObject_GetAttrString(numpy.get(), "int64"));
  if (!ndarray.get() || !dtype_type.get() || !float64.get() || !int64.get()) {
    return nullptr;
  }
  Ref native_dtype(PyObject_CallOneArg(dtype_type.get(), float64.get()));
  if (!native_dtype.get()) return nullptr;
  Ref native_int64(PyObject_CallOneArg(dtype_type.get(), int64.get()));
  if (!native_int64.get()) return nullptr;
  PyObject *module = PyModule_Create(&kModule);
  if (!module) return nullptr;
  Py_XSETREF(g_ndarray_type, ndarray.release());
  Py_XSETREF(g_float64_dtype, native_dtype.release());
  Py_XSETREF(g_int64_dtype, native_int64.release());
  return module;
}
