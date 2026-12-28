cask "retype" do
  arch arm: "arm64", intel: "x64"

  version "0.3.23"
  sha256 arm:   "14396eeda2e1198ef67317af3fda90a6d6c36774758c7dd51f6b83356247b0b5",
         intel: "de3898d79da98aba290355065106138ac9a947fa9a66e20ce0625383318dbc09"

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
