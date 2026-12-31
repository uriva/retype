cask "retype" do
  arch arm: "arm64", intel: "x64"

  version "0.3.33"
  sha256 arm:   "4b138a6c4bc8dd781b617fe4aa18750808b93b583a1f3128583896200e2fe2b8",
         intel: "a803169b5f197a7d529c6b6046d620e8cd1f9d483971e1105ee78da1d168cd74"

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
