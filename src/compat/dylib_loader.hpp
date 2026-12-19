#pragma once
// Self-contained dynamic-library helpers for score and standalone hosts.
// Keep them addon-owned: libossia provides different helpers with the same names.
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
namespace sherpa_compat
{
#ifdef _WIN32
// Paths are UTF-8 strings, converted to UTF-16 at the Win32 boundary: the ANSI
// functions would read them in the ANSI code page, which garbles any non-ASCII
// character and cannot spell most of them, so a plugin installed under e.g.
// C:\Users\<non-ASCII name>\ would not find its libraries.
namespace detail
{
inline std::wstring widen(std::string_view s)
{
  std::wstring w;
  if(!s.empty())
  {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    w.resize(n);
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
  }
  return w;
}

inline std::string narrow(std::wstring_view w)
{
  std::string s;
  if(!w.empty())
  {
    const int n = WideCharToMultiByte(
        CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    s.resize(n);
    WideCharToMultiByte(
        CP_UTF8, 0, w.data(), (int)w.size(), s.data(), n, nullptr, nullptr);
  }
  return s;
}

inline std::string module_file(HMODULE hm)
{
  std::wstring buf(32768, L'\0');
  buf.resize(GetModuleFileNameW(hm, buf.data(), (DWORD)buf.size()));
  return narrow(buf);
}
}
#endif

class dylib_loader
{
public:
  //! @param so a library name or path; UTF-8 on Windows
  explicit dylib_loader(const char* const so)
  {
#ifdef _WIN32
    impl = (void*)LoadLibraryW(detail::widen(so).c_str());
#else
    impl = dlopen(so, RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
#endif
    if(!impl)
    {
      throw std::runtime_error(std::string(so) + ": not found. ");
    }
  }

  explicit dylib_loader(std::vector<std::string_view> sos)
  {
    if(sos.empty())
      throw std::runtime_error("No shared object specified");

    for(const auto so : sos)
    {
#ifdef _WIN32
      impl = (void*)LoadLibraryW(detail::widen(so).c_str());
#else
      impl = dlopen(so.data(), RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
#endif
      if(impl)
        return;
    }

    throw std::runtime_error(std::string(sos[0]) + ": not found. ");
  }

  dylib_loader(const dylib_loader&) noexcept = delete;
  dylib_loader& operator=(const dylib_loader&) noexcept = delete;
  dylib_loader(dylib_loader&& other) noexcept
  {
    impl = other.impl;
    other.impl = nullptr;
  }

  dylib_loader& operator=(dylib_loader&& other) noexcept
  {
    impl = other.impl;
    other.impl = nullptr;
    return *this;
  }

  ~dylib_loader()
  {
    if(impl)
    {
#ifdef _WIN32
      FreeLibrary((HMODULE)impl);
#else
      dlclose(impl);
#endif
    }
  }

  template <typename T>
  T symbol(const char* const sym) const noexcept
  {
#ifdef _WIN32
    return (T)GetProcAddress((HMODULE)impl, sym);
#else
    return (T)dlsym(impl, sym);
#endif
  }

  operator bool() const { return bool(impl); }

private:
  void* impl{};
};

// UTF-8 on Windows, as dylib_loader expects
inline std::string get_exe_folder()
{
  std::string path;
#if defined(_WIN32)
  path = detail::module_file(nullptr);
#elif defined(__APPLE__)
  char buf[16384];
  uint32_t size = sizeof(buf);
  if(_NSGetExecutablePath(buf, &size) == 0)
    path = buf;
#else
  char buf[16384];
  ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf));
  if(n > 0)
    path.assign(buf, (std::size_t)n);
#endif
  auto pos = path.find_last_of("/\\");
  if(pos != std::string::npos)
    path.resize(pos);
  return path;
}

// Directory of the shared library / plugin that contains THIS code (as opposed
// to the host executable). When loaded as a Max / TouchDesigner / Godot plugin,
// get_exe_folder() returns the host app's folder, not the plugin's -- so the
// sherpa libraries bundled inside the plugin's own package can't be found
// relative to it. dladdr / GetModuleHandleEx resolve a function address back to
// its module file. Falls back to get_exe_folder() if resolution fails.
// UTF-8 on Windows, as dylib_loader expects.
inline std::string get_module_folder()
{
  std::string path;
#if defined(_WIN32)
  HMODULE hm = nullptr;
  if(GetModuleHandleExW(
         GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
             | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
         reinterpret_cast<LPCWSTR>(&get_module_folder), &hm)
     != 0)
    path = detail::module_file(hm);
#else
  Dl_info info{};
  if(dladdr(reinterpret_cast<const void*>(&get_module_folder), &info)
     && info.dli_fname)
    path = info.dli_fname;
#endif
  if(path.empty())
    return get_exe_folder();
  auto pos = path.find_last_of("/\\");
  if(pos != std::string::npos)
    path.resize(pos);
  return path;
}
}
