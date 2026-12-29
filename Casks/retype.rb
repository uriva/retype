cask "retype" do
  arch arm: "arm64", intel: "x64"

  version "0.3.27"
  sha256 arm:   "b5caf0132ad0b0b79c78270d90db1a2fcaebbea6e41ce7ee0cea7c63c1370d73",
         intel: "d592d74b579037e4cd99f8f21b2c8c9a00e360b6ca081e02cf7df9c7d5b3fbba"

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
