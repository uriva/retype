cask "retype" do
  arch arm: "arm64", intel: "x64"

  version "0.3.22"
  sha256 arm:   "510c004bc471702489be079c3299bf0e3fb5fffcc8efe49abc7aecad3b3d434b",
         intel: "b86abf9bbf7bde196953d252d70884fc39adcf7332298cb9704b5a4eec077213"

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
