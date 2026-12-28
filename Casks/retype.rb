cask "retype" do
  arch arm: "arm64", intel: "x64"

  version "0.3.21"
  sha256 arm:   "fad1cb171c82f6f0e1ac3df7df088fd5889ebddf27b7ba583cf7fcc5b5607b8e",
         intel: "0837624a7dfea27745a0813eff754e147b13a23c67a0e6d4643f88364bc96948"

  url "https://github.com/uriva/retype/releases/download/v#{version}/Retype-v#{version}-macos-#{arch}.dmg"
  name "Retype"
  desc "100% local desktop autocorrect and automatic keyboard language switcher"
  homepage "https://retype.uriv.me/"

  livecheck do
    url :url
    strategy :github_latest
  end

  depends_on macos: ">= :monterey"

  app "Retype.app"

  uninstall quit:      "me.uriv.retype",
            launchctl: "me.uriv.retype"

  zap trash: [
    "~/.config/retype",
    "~/Library/LaunchAgents/me.uriv.retype.plist",
  ]

  caveats <<~EOS
    Because early releases are not yet Apple-notarized, macOS may ask you to allow
    Retype on first launch:
      System Settings -> Privacy & Security -> Allow Anyway
    (or run: xattr -cr /Applications/Retype.app)

    Then grant Accessibility permission when prompted so Retype can watch and fix
    keystrokes locally.
  EOS
end
