Name:           spa-aec-dtln
Version:        0.1.0
Release:        1%{?dist}
Summary:        DTLN-aec neural echo-cancel backend for PipeWire
License:        MIT
URL:            https://github.com/caioquirino/spa-aec-dtln
ExclusiveArch:  x86_64
Source0:        %{name}-%{version}.tar.gz
Source1:        %{name}-models-%{version}.tar.gz

BuildRequires:  meson
BuildRequires:  gcc-c++
BuildRequires:  pkgconfig(libspa-0.2)
BuildRequires:  pkgconfig(libonnxruntime)
Requires:       pipewire
Recommends:     uv

%description
An SPA audio.aec plugin for libpipewire-module-echo-cancel that runs the DTLN-aec neural echo
canceller through ONNX Runtime.

The package includes the DTLN-aec pretrained models converted to ONNX (no retraining) from
https://github.com/breizhn/DTLN-aec by Nils L. Westhausen and Bernd T. Meyer; see the NOTICE file
in the documentation directory. spa-aec-dtln-install-models can re-create them in the user
directory.

%prep
%autosetup
# Converted models (models/*.onnx), produced once by the release pipeline from the pinned
# upstream TFLite files (tools/convert_models.py).
tar -xzf %{SOURCE1}

%build
%meson
%meson_build

%check
%meson_test

%install
%meson_install

%files
%license LICENSE NOTICE
%{_bindir}/spa-aec-dtln-install-models
%{_libdir}/spa-0.2/aec/libspa-aec-dtln.so
%{_datadir}/spa-aec-dtln/
%doc %{_docdir}/spa-aec-dtln/

%changelog
* Tue Dec 08 2026 Caio Quirino <3126925+caioquirino@users.noreply.github.com> - 0.1.0-1
- Initial packaged release
