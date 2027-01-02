cask "retype" do
  arch arm: "arm64", intel: "x64"

  version "0.3.37"
  sha256 arm:   "d7f213a604697a97a7ed71c9649bb1cdde3f502a6c3708555d3a30fbc861aa4c",
         intel: "a0ffc5a589287e22b1e33257decfefb279085fa1607203d4447749ab326479fd"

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
      xattr -cr #{appdir}/Retype.app
    (or open System Settings -> Privacy & Security -> Open Anyway on macOS Sequoia / Allow Anyway on older macOS).

    You can test it offline before granting Accessibility permission:
      retype test "definately wroks teh akuo"

    Then grant Accessibility permission when prompted so Retype can fix typos
    and switch layouts locally. After upgrading an unsigned build, if the menu bar
    shows "⇄ !", toggle Retype off and back on in Privacy & Security -> Accessibility.
  EOS
end
