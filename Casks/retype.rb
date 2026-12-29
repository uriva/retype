cask "retype" do
  arch arm: "arm64", intel: "x64"

  version "0.3.28"
  sha256 arm:   "f9f6ad33e3d5b22fc74567c7477b4245c6917425c85c95fe2eeb21732239ec95",
         intel: "db037b5477c139c2a743ad13dc85045af0f4e8f6fcd0b550ca1a87f3a9bac304"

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
