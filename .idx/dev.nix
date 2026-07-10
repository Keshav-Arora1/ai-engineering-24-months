# To learn more about how to use Nix to configure your environment
# see: https://developers.google.com/idx/guides/customize-idx-env
{ pkgs, ... }: {
  # Which nixpkgs channel to use.
  channel = "stable-24.05";
  # Use https://search.nixos.org/packages to find packages
  packages = [
    pkgs.git
    pkgs.github-cli
  ];
  idx = {
    # Search for the extensions you want on https://open-vsx.org/ and use "publisher.id"
    extensions = [
      "github.vscode-pull-request-github"
    ];
    workspace = {
      # Runs when a workspace is first created
      onCreate = {
        # Default files to open
        default.openFiles = [ "README.md" ];
      };
    };
  };
}
