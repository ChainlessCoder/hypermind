{
  description = "Zig 0.17.1";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      version = "0.17.1";

      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];

      releases = {
        x86_64-linux = {
          target = "x86_64-linux";
          sha256 = "3581863e3cbcfd0fce0efc682ce7e9e93da96668a977791d356a26d2a7e9b17a";
        };
        aarch64-linux = {
          target = "aarch64-linux";
          sha256 = "a1546d5646eb184437918d6635ca6b762a0e889eac09cef720ee7a1ed3fe7795";
        };
        x86_64-darwin = {
          target = "x86_64-macos";
          sha256 = "9af07b20319fbd0c92ee46ad23e81d6a782b1aaea2cfb8dcbff35f1d2c7ddbb7";
        };
        aarch64-darwin = {
          target = "aarch64-macos";
          sha256 = "75f1bc7a1e9852f17ec9a0c1895f767c4ec56d46bc8a834920eece1d0359dd8d";
        };
      };

      forAllSystems = nixpkgs.lib.genAttrs systems;

      zigFor = system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          release = releases.${system};
        in
        pkgs.stdenvNoCC.mkDerivation {
          pname = "zig";
          inherit version;

          src = pkgs.fetchurl {
            url = "https://ziglang.org/download/${version}/zig-${release.target}-${version}.tar.xz";
            inherit (release) sha256;
          };

          sourceRoot = "zig-${release.target}-${version}";
          dontConfigure = true;
          dontBuild = true;

          installPhase = ''
            runHook preInstall
            install -Dm755 zig $out/bin/zig
            cp -r lib $out/lib
            runHook postInstall
          '';

          meta = {
            description = "Zig compiler and toolchain";
            homepage = "https://ziglang.org/";
            license = pkgs.lib.licenses.mit;
            mainProgram = "zig";
            platforms = systems;
            sourceProvenance = [ pkgs.lib.sourceTypes.binaryNativeCode ];
          };
        };
    in
    {
      packages = forAllSystems (system:
        let
          zig = zigFor system;
        in
        {
          default = zig;
          inherit zig;
        });

      apps = forAllSystems (system: {
        default = {
          type = "app";
          program = "${self.packages.${system}.default}/bin/zig";
        };
      });

      devShells = forAllSystems (system: {
        default = nixpkgs.legacyPackages.${system}.mkShell {
          packages = [ self.packages.${system}.default ];
        };
      });
    };
}