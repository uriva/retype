cask "retype" do
  arch arm: "arm64", intel: "x64"

  version "0.3.25"
  sha256 arm:   "a081afb0678b44a251913c35c61699e44f607e4d160b2869a440ae242efa07fc",
         intel: "1726d2ac6497ef811df8f978db097a6f2baad1a2ba911a1685efba0874eb7435"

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
  binary "#{appdir}/Retype.app/Contents/MacOS/Retype", target: "retype"

  uninstall quit:      "me.uriv.retype",
            launchctl: "me.uriv.retype"

  zap trash: [
    "~/.config/retype",
    "~/Library/LaunchAgents/me.uriv.retype.plist",
  ]

  caveats <<~EOS
    Retype is currently unsigned. If macOS blocks first launch, run:
      xattr -cr /Applications/Retype.app
    (or allow it in System Settings -> Privacy & Security -> Allow Anyway).

    You can test it offline before granting Accessibility permission:
      retype test "definately wroks teh akuo"

    Then grant Accessibility permission when prompted so Retype can fix typos
    and switch layouts locally.
  EOS
end
