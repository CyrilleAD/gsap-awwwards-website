import { useLanguage } from '../contexts/LanguageContext';

const NavBar = () => {
  const { language, toggleLanguage } = useLanguage();

  return (
    <nav className="fixed top-0 left-0 right-0 z-50 md:p-9 p-3 flex justify-between items-center">
      <img src="/images/nav-logo.svg" alt="nav-logo" className="md:w-24 w-20" />
      
      <button 
        onClick={toggleLanguage}
        className="bg-light-brown hover:bg-mid-brown text-dark-brown font-bold py-2 px-4 rounded-full transition-colors duration-300 text-sm md:text-base"
      >
        {language}
      </button>
    </nav>
  );
};

export default NavBar;
